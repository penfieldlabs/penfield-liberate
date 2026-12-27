"""Thin delegation bridge to ``penfield_import`` + ``penfield_auth`` (v2.0.1+).

Zero duplicated Penfield uploader, checkpoint, rate-limiter, or OAuth code:
- Core zero-LLM commands (``inspect``, ``export``, ``verify``, ``bundle``) NEVER import
  ``penfield_import`` or ``penfield_auth`` and stay strictly PyYAML-only.
- Auth commands (``--login``, ``--logout``, ``--auth-status``) delegate to ``penfield_auth``
  scoped under ``oauth_profile("penfield-liberate", ~/.config/penfield-liberate, ...)``.
- Bundle & vault upload (``push`` / ``--penfield``) copies the archive into a private
  TOCTOU-safe snapshot, enforces full ZIP resource/section/Gold/DNR preflight, validates
  checkpoint paths against symlinks, and delegates straight to
  ``penfield_import.run_zip_import()``.
"""

from __future__ import annotations

import importlib
import json
import os
import posixpath
import re
import stat
import sys
import tempfile
import urllib.parse
import zipfile
import zlib
from pathlib import Path
from typing import Any

from ..output.bundle import build_bundle
from ..schema import PENFIELD_PROTECTED_TYPES, PENFIELD_WRITABLE_TYPES
from ..util import reject_symlink_path
from ..vault_io import classify_gold_eligibility, parse_dnr_value

API_BASE = os.environ.get("PENFIELD_API_BASE", "https://api.penfield.app")
DEV_API_BASE = "https://api-dev.penfield.app"

OAUTH_CLIENT_NAME = "penfield-liberate"
OAUTH_CACHE_DIR = Path.home() / ".config" / "penfield-liberate"
OAUTH_SCOPES = "read write offline_access"

_ZIP_CHECKPOINT_FILENAME = ".penfield_zip_import_checkpoint.json"
_CONTENT_ARTIFACT_REF_RE = re.compile(
    r"\*\[Content truncated\. Full document: (/[^\]\r\n]+)\]\*\s*$"
)
_MAX_ZIP_LINE_BYTES = 16 * 1024 * 1024
_MAX_ARCHIVE_FILE_BYTES = 512 * 1024 * 1024
_MAX_ARCHIVE_MEMBERS = 50_000
_MAX_UNCOMPRESSED_BYTES = 512 * 1024 * 1024
_ALLOWED_TOP_LEVEL_MEMBERS = frozenset(
    {
        "manifest.json",
        "memories.jsonl",
        "relationships.jsonl",
        "contexts.jsonl",
        "artifacts.jsonl",
        "documents.jsonl",
    }
)
_INSTALL_HINT = (
    "error: optional dependency 'penfield_import' is required for Penfield authentication "
    "and API upload.\n"
    "  Install from a local clone: pip install -e '.[penfield]'\n"
    "  Or from GitHub: pip install 'penfield-liberate[penfield] @ "
    "git+https://github.com/penfieldlabs/penfield-liberate.git@v0.1.0'"
)


def _import_penfield() -> tuple[Any, Any, Any]:
    """Lazy-import penfield_import, penfield_auth, and penfield_io on demand."""
    try:
        penfield_auth = importlib.import_module("penfield_auth")
        penfield_import = importlib.import_module("penfield_import")
        penfield_io = importlib.import_module("penfield_io")
    except ModuleNotFoundError as exc:
        raise SystemExit(_INSTALL_HINT) from exc
    return penfield_import, penfield_auth, penfield_io


def _safe_url_label(raw_url: str) -> str:
    """Return a sanitized scheme/host summary without userinfo, query strings, or tokens."""
    try:
        parts = urllib.parse.urlsplit((raw_url or "").strip())
        if parts.scheme and parts.hostname:
            host = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
            return f"{parts.scheme}://{host}"
    except ValueError:
        pass
    return "<invalid-url>"


def _validate_api_origin(base_url: str, penfield_io: Any) -> str:
    """Validate *base_url* as a clean origin (no path, query, fragment, or userinfo)."""
    raw = (base_url or "").strip()
    try:
        parts = urllib.parse.urlsplit(raw)
        if (parts.path and parts.path != "/") or parts.query or parts.fragment:
            raise ValueError("API base URL must be an origin without path, query, or fragment")
        return str(penfield_io.origin(raw))
    except ValueError as exc:
        label = _safe_url_label(raw)
        raise SystemExit(f"error: invalid Penfield API URL ({label}): {exc}") from exc


def _oauth_profile_ctx(penfield_auth: Any) -> Any:
    return penfield_auth.oauth_profile(OAUTH_CLIENT_NAME, OAUTH_CACHE_DIR, OAUTH_SCOPES)


def _validate_checkpoint_dir(ckpt_dir: Path) -> None:
    """Reject symlinked checkpoint directory, checkpoint file, or lock file (and ancestors)."""
    reject_symlink_path(ckpt_dir, check_all_ancestors=True)
    ckpt_file = ckpt_dir / _ZIP_CHECKPOINT_FILENAME
    reject_symlink_path(ckpt_file, check_all_ancestors=True)
    lock_file = ckpt_file.with_name(ckpt_file.name + ".lock")
    reject_symlink_path(lock_file, check_all_ancestors=True)


def _copy_bounded_snapshot(src: Path, dst: Path) -> None:
    """Copy *src* to private 0600 *dst* enforcing ``_MAX_ARCHIVE_FILE_BYTES``."""
    copied = 0
    fd = os.open(str(dst), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as out_fh, src.open("rb") as in_fh:
            while True:
                chunk = in_fh.read(262_144)
                if not chunk:
                    break
                copied += len(chunk)
                if copied > _MAX_ARCHIVE_FILE_BYTES:
                    raise ValueError(
                        f"Bundle archive {src.name} exceeds safety size limit "
                        f"({_MAX_ARCHIVE_FILE_BYTES} bytes)"
                    )
                out_fh.write(chunk)
    except Exception:
        dst.unlink(missing_ok=True)
        raise


def _iter_bounded_jsonl(
    zf: zipfile.ZipFile, member: str, read_budget: list[int]
) -> list[tuple[int, dict[str, Any]]]:
    rows: list[tuple[int, dict[str, Any]]] = []
    with zf.open(member, "r") as stream:
        for line_no, raw in enumerate(
            iter(lambda: stream.readline(_MAX_ZIP_LINE_BYTES + 1), b""), 1
        ):
            if len(raw) > _MAX_ZIP_LINE_BYTES:
                raise ValueError(f"{member} line {line_no} exceeds {_MAX_ZIP_LINE_BYTES} bytes")
            read_budget[0] += len(raw)
            if read_budget[0] > _MAX_UNCOMPRESSED_BYTES:
                raise ValueError(
                    f"Bundle decompression exceeded safety budget ({_MAX_UNCOMPRESSED_BYTES} bytes)"
                )
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"{member} line {line_no}: invalid UTF-8 JSON ({exc})") from exc
            if not isinstance(rec, dict):
                raise ValueError(f"{member} line {line_no}: expected JSON object")
            rows.append((line_no, rec))
    return rows


def _preflight_bundle_zip(
    zip_path: Path,
    *,
    include_raw_conversations: bool = False,
) -> None:
    """Enforce ZIP archive safety, section, Gold-only, and DNR boundaries on *zip_path*."""
    reject_symlink_path(zip_path, check_all_ancestors=True)
    if not zip_path.is_file():
        raise ValueError(f"Invalid bundle file: {zip_path}")

    ore_count = 0
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            infos = zf.infolist()
            if len(infos) > _MAX_ARCHIVE_MEMBERS:
                raise ValueError(
                    f"ZIP bundle {zip_path.name} exceeds member limit ({_MAX_ARCHIVE_MEMBERS})"
                )
            names = [info.filename for info in infos]
            name_set = set(names)
            if len(name_set) != len(infos):
                raise ValueError(f"Duplicate archive member name in ZIP bundle {zip_path.name}")

            declared_total = 0
            artifact_members: set[str] = set()
            for info in infos:
                mode = (info.external_attr >> 16) & 0o170000
                if mode == stat.S_IFLNK:
                    raise ValueError(
                        f"Refusing symlink member {info.filename!r} in ZIP bundle {zip_path.name}"
                    )
                if info.flag_bits & 0x1:
                    raise ValueError(
                        f"Refusing encrypted member {info.filename!r} in ZIP bundle {zip_path.name}"
                    )
                declared_total += info.file_size
                if info.file_size > _MAX_UNCOMPRESSED_BYTES or (
                    declared_total > _MAX_UNCOMPRESSED_BYTES
                ):
                    raise ValueError(
                        f"ZIP bundle {zip_path.name} uncompressed size exceeds safety budget "
                        f"({_MAX_UNCOMPRESSED_BYTES} bytes)"
                    )
                if info.filename in _ALLOWED_TOP_LEVEL_MEMBERS:
                    continue
                if info.filename.startswith("artifacts/") and not info.is_dir():
                    artifact_members.add(info.filename)
                    continue
                raise ValueError(
                    f"Refusing unexpected archive member {info.filename!r} "
                    f"in ZIP bundle {zip_path.name}"
                )

            if "memories.jsonl" not in name_set:
                raise ValueError(f"ZIP bundle missing memories.jsonl: {zip_path.name}")

            read_budget = [0]

            # Reject non-empty contexts.jsonl and documents.jsonl on Liberate bundle pushes.
            for forbidden_sec in ("contexts.jsonl", "documents.jsonl"):
                if forbidden_sec in name_set:
                    sec_rows = _iter_bounded_jsonl(zf, forbidden_sec, read_budget)
                    if sec_rows:
                        raise ValueError(
                            f"Refusing to push {len(sec_rows)} record(s) in {forbidden_sec} "
                            f"from {zip_path.name}: Liberate push supports memories, "
                            "relationships, and memory-referenced artifacts only."
                        )

            declared_artifact_paths: set[str] = set()
            for line_no, rec in _iter_bounded_jsonl(zf, "memories.jsonl", read_budget):
                if "metadata" in rec and rec["metadata"] is not None:
                    if not isinstance(rec["metadata"], dict):
                        raise ValueError(
                            f"memories.jsonl line {line_no}: metadata must be a JSON object"
                        )
                    meta: dict[str, Any] = rec["metadata"]
                else:
                    meta = {}

                is_dnr, malformed_dnr = parse_dnr_value(meta.get("do_not_remember"))
                if is_dnr or malformed_dnr:
                    detail_dnr = (
                        "malformed do_not_remember value"
                        if malformed_dnr
                        else "do_not_remember records are excluded from Penfield push"
                    )
                    raise ValueError(
                        f"Refusing to push do_not_remember record in {zip_path.name} "
                        f"(memories.jsonl line {line_no}): {detail_dnr}."
                    )

                raw_mt = rec.get("memory_type")
                if not isinstance(raw_mt, str) or not raw_mt.strip():
                    raise ValueError(
                        f"Refusing to push ineligible record in {zip_path.name} "
                        f"(memories.jsonl line {line_no}: missing memory_type)."
                    )
                mt = raw_mt.strip().lower()
                if mt in PENFIELD_PROTECTED_TYPES:
                    raise ValueError(
                        f"Refusing to push protected memory_type {mt!r} in "
                        f"{zip_path.name} (memories.jsonl line {line_no})."
                    )
                if mt not in PENFIELD_WRITABLE_TYPES:
                    raise ValueError(
                        f"Refusing to push unsupported memory_type {mt!r} in "
                        f"{zip_path.name} (memories.jsonl line {line_no})."
                    )
                if meta.get("protected_source_type"):
                    raise ValueError(
                        f"Refusing to push protected source record in {zip_path.name} "
                        f"(memories.jsonl line {line_no})."
                    )

                note_type = meta.get("note_type")
                vp_raw = str(meta.get("vault_path") or "")
                if note_type is None:
                    if mt == "conversation":
                        if not include_raw_conversations:
                            ore_count += 1
                            continue
                        # Explicit raw opt-in: still enforce stub/traversal/non-conv Ore guards!
                        norm_vp = posixpath.normpath(vp_raw.replace("\\", "/")).lstrip("/")
                        if vp_raw and norm_vp.lower().startswith("artifacts/"):
                            raise ValueError(
                                f"Refusing to push ineligible record in {zip_path.name} "
                                f"(memories.jsonl line {line_no}: non-conversation artifact path)."
                            )
                        cls, detail = classify_gold_eligibility(
                            note_id=str(rec.get("id") or ""),
                            note_type="conversation",
                            memory_type=mt,
                            body=str(rec.get("content") or ""),
                            metadata=meta,
                            title=str(meta.get("title") or ""),
                            vault_path=vp_raw,
                        )
                        if cls == "ineligible":
                            raise ValueError(
                                f"Refusing to push ineligible record in {zip_path.name} "
                                f"(memories.jsonl line {line_no}: {detail})."
                            )
                        ore_count += 1
                    else:
                        raise ValueError(
                            f"Refusing to push ineligible record in {zip_path.name} "
                            f"(memories.jsonl line {line_no}: missing metadata.note_type). "
                            "Only validated distilled memories and native context items may be "
                            "pushed."
                        )
                else:
                    cls, detail = classify_gold_eligibility(
                        note_id=str(rec.get("id") or ""),
                        note_type=note_type,
                        memory_type=mt,
                        body=str(rec.get("content") or ""),
                        metadata=meta,
                        title=str(meta.get("title") or ""),
                        vault_path=vp_raw,
                    )
                    if cls == "ineligible":
                        raise ValueError(
                            f"Refusing to push ineligible record in {zip_path.name} "
                            f"(memories.jsonl line {line_no}: {detail}). Only validated distilled "
                            "memories and native context items may be pushed to Penfield."
                        )
                    if cls == "ore":
                        ore_count += 1

                art_path_val = meta.get("artifact_path")
                if isinstance(art_path_val, str) and art_path_val.strip():
                    declared_artifact_paths.add(art_path_val.strip())
                rec_content = rec.get("content")
                if isinstance(rec_content, str):
                    m_art = _CONTENT_ARTIFACT_REF_RE.search(rec_content)
                    if m_art:
                        declared_artifact_paths.add(m_art.group(1).strip())

            # Validate artifacts.jsonl: EVERY artifact must be declared by an eligible memory!
            listed_artifact_entries: set[str] = set()
            if "artifacts.jsonl" in name_set:
                for line_no, arec in _iter_bounded_jsonl(zf, "artifacts.jsonl", read_budget):
                    apath = arec.get("path")
                    if not isinstance(apath, str) or not apath.startswith("/"):
                        raise ValueError(
                            f"artifacts.jsonl line {line_no}: invalid artifact path {apath!r}"
                        )
                    if apath not in declared_artifact_paths:
                        raise ValueError(
                            f"Refusing to push orphaned artifact {apath!r} in {zip_path.name} "
                            f"(artifacts.jsonl line {line_no}): not referenced by any eligible "
                            "memory record."
                        )
                    listed_artifact_entries.add("artifacts" + apath)

            unreferenced_blobs = sorted(artifact_members - listed_artifact_entries)
            if unreferenced_blobs:
                raise ValueError(
                    f"Refusing to push unreferenced artifact blob(s) in {zip_path.name}: "
                    f"{unreferenced_blobs[:3]!r}"
                )
    except (zipfile.BadZipFile, NotImplementedError, zlib.error, RuntimeError, OSError) as exc:
        raise ValueError(f"Invalid or corrupt ZIP bundle {zip_path.name}: {exc}") from exc

    if ore_count > 0 and not include_raw_conversations:
        raise ValueError(
            f"Refusing to push {ore_count} raw source record(s) from {zip_path.name} to Penfield "
            "(conversations/artifacts/project_docs). Distill these records first, or "
            "pass --include-raw-conversations to override."
        )


def handle_auth_command(args: Any, base_url: str = API_BASE) -> int:
    """Handle ``--login``, ``--logout``, and ``--auth-status`` via ``penfield_auth``."""
    login = bool(getattr(args, "login", False))
    logout = bool(getattr(args, "logout", False))
    auth_status = bool(getattr(args, "auth_status", False))
    if sum((login, logout, auth_status)) > 1:
        raise SystemExit("error: --login, --logout, and --auth-status are mutually exclusive.")
    if getattr(args, "all_origins", False) and not logout:
        raise SystemExit("error: --all-origins can only be used with --logout.")
    if getattr(args, "estimate_only", False):
        raise SystemExit(
            "error: --estimate-only cannot be combined with --login, --logout, or --auth-status."
        )
    if getattr(args, "dry_run", False) and (login or logout or auth_status):
        raise SystemExit(
            "error: --dry-run cannot be combined with --login, --logout, or --auth-status."
        )

    _penfield_import, penfield_auth, penfield_io = _import_penfield()

    try:
        with _oauth_profile_ctx(penfield_auth):
            if logout:
                if getattr(args, "all_origins", False):
                    penfield_auth.clear_tokens(None)
                    print("Logged out (tokens cleared for all origins).")
                else:
                    api_origin = _validate_api_origin(base_url, penfield_io)
                    penfield_auth.clear_tokens(api_origin)
                    print(f"Logged out (tokens cleared for {api_origin}).")
                return 0

            if login:
                if getattr(args, "api_key_file", None) or getattr(args, "api_key_prompt", False):
                    raise SystemExit(
                        "error: --api-key-file / --api-key-prompt cannot be used with --login. "
                        "Pass --api-key-file, --api-key-prompt, or set PENFIELD_API_KEY directly "
                        "when running 'push' or '--penfield'."
                    )
                if not sys.stdin.isatty():
                    raise SystemExit(
                        "error: --login requires an interactive terminal for OAuth device flow. "
                        "Run interactively or set PENFIELD_API_KEY."
                    )
                api_origin = _validate_api_origin(base_url, penfield_io)
                penfield_auth.get_valid_token(
                    api_url=api_origin,
                    force_reauth=bool(getattr(args, "reauth", False)),
                )
                print(f"Authenticated with {api_origin}.")
                return 0

            if auth_status:
                api_origin = _validate_api_origin(base_url, penfield_io)
                status = penfield_auth.token_status(api_origin)
                if status is None:
                    print(f"Not authenticated for {api_origin}.")
                else:
                    if not status.get("expired"):
                        desc = "valid"
                    elif status.get("has_refresh_token"):
                        desc = "expired (will refresh)"
                    else:
                        desc = "expired (no refresh_token; run --login)"
                    print(f"Authenticated for {api_origin}; access token {desc}.")
                return 0
    except (penfield_auth.AuthError, ValueError, OSError) as exc:
        raise SystemExit(f"error: {exc}") from exc
    return 0


def push_bundle_zip(
    zip_path: Path,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    checkpoint_dir: Path | str | None = None,
    dry_run: bool = False,
    reset: bool = False,
    include_raw_conversations: bool = False,
    _already_private_snapshot: bool = False,
) -> int:
    """Snapshot, preflight, and delegate *zip_path* upload to ``penfield_import``."""
    bpath = Path(zip_path)
    reject_symlink_path(bpath, check_all_ancestors=True)
    if not bpath.is_file():
        raise ValueError(f"Invalid bundle file: {bpath}")
    if bpath.stat().st_size > _MAX_ARCHIVE_FILE_BYTES:
        raise ValueError(
            f"Bundle archive {bpath.name} exceeds safety size limit "
            f"({_MAX_ARCHIVE_FILE_BYTES} bytes)"
        )

    eff_ckpt_dir = Path(checkpoint_dir).expanduser() if checkpoint_dir else bpath.parent
    _validate_checkpoint_dir(eff_ckpt_dir)

    def _run_on_verified_zip(target_zip: Path) -> int:
        _preflight_bundle_zip(target_zip, include_raw_conversations=include_raw_conversations)

        penfield_import, penfield_auth, penfield_io = _import_penfield()
        api_origin = _validate_api_origin(base_url or API_BASE, penfield_io)
        eff_api_key = (
            (api_key or "").strip() or os.environ.get("PENFIELD_API_KEY", "").strip() or None
        )

        def _client_factory() -> Any:
            if eff_api_key:
                return penfield_import.PenfieldClient(base_url=api_origin, api_key=eff_api_key)

            with _oauth_profile_ctx(penfield_auth):
                try:
                    status = penfield_auth.token_status(api_origin)
                    if not sys.stdin.isatty():
                        # Non-interactive: NEVER enter device-code polling!
                        if status is None:
                            raise ValueError(
                                f"Not authenticated for {api_origin} in non-interactive mode. "
                                "Run 'penfield-liberate --login' interactively or set "
                                "PENFIELD_API_KEY."
                            )
                        if status.get("expired"):
                            if not status.get("has_refresh_token"):
                                raise ValueError(
                                    f"Cached OAuth token for {api_origin} expired with no "
                                    "refresh_token. Run 'penfield-liberate --login' interactively "
                                    "or set PENFIELD_API_KEY."
                                )
                            refreshed = penfield_auth.refresh_oauth_token(api_url=api_origin)
                            if not refreshed:
                                raise ValueError(
                                    f"Cached OAuth token for {api_origin} expired and refresh "
                                    "failed. Run 'penfield-liberate --login' interactively or "
                                    "set PENFIELD_API_KEY."
                                )
                            access_tok = refreshed.access_token
                            expires_in = refreshed.expires_in
                        else:
                            # Token is confirmed non-expired via public token_status(); delegate
                            # to public get_valid_token() (hits its Priority-1 cached-token path).
                            auth_result = penfield_auth.get_valid_token(api_url=api_origin)
                            access_tok = auth_result.access_token
                            expires_in = auth_result.expires_in
                    else:
                        auth_result = penfield_auth.get_valid_token(api_url=api_origin)
                        access_tok = auth_result.access_token
                        expires_in = auth_result.expires_in
                except (penfield_auth.AuthError, OSError) as exc:
                    raise ValueError(
                        f"Penfield authentication failed for {api_origin}: {exc}. "
                        "Run 'penfield-liberate --login' or set PENFIELD_API_KEY."
                    ) from exc

            def _on_token_refresh() -> tuple[str, int | None] | None:
                with _oauth_profile_ctx(penfield_auth):
                    refreshed = penfield_auth.refresh_oauth_token(api_url=api_origin)
                    if refreshed:
                        return refreshed.access_token, refreshed.expires_in
                    return None

            return penfield_import.PenfieldClient(
                base_url=api_origin,
                access_token=access_tok,
                token_expiry_seconds=expires_in,
                on_token_refresh=_on_token_refresh,
            )

        with _oauth_profile_ctx(penfield_auth):
            return int(
                penfield_import.run_zip_import(
                    target_zip,
                    None,
                    checkpoint_dir=eff_ckpt_dir,
                    dry_run=dry_run,
                    reset=reset,
                    client_factory=_client_factory,
                )
            )

    if _already_private_snapshot:
        return _run_on_verified_zip(bpath)

    with tempfile.TemporaryDirectory(prefix="liberate-snap-") as tmp:
        snap_dir = Path(tmp).resolve()
        if os.name == "posix":
            os.chmod(snap_dir, 0o700)
        snap_zip = snap_dir / "bundle-snapshot.zip"
        _copy_bounded_snapshot(bpath, snap_zip)
        return _run_on_verified_zip(snap_zip)


def push_vault(
    vault_dir: Path,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    checkpoint_dir: Path | str | None = None,
    dry_run: bool = False,
    reset: bool = False,
    include_raw_conversations: bool = False,
    restrict_ids: set[str] | None = None,
    restrict_paths: set[str] | None = None,
    content_overrides: dict[str, Any] | None = None,
) -> int:
    """Build a deterministic Gold-only ``1.0.0`` bundle in a private temp dir and push it."""
    raw_vdir = Path(vault_dir)
    reject_symlink_path(raw_vdir, check_all_ancestors=True)
    vdir = raw_vdir.resolve()
    eff_ckpt_dir = (
        Path(checkpoint_dir).expanduser() if checkpoint_dir else (vdir / ".penfield-checkpoint")
    )
    _validate_checkpoint_dir(eff_ckpt_dir)

    with tempfile.TemporaryDirectory(prefix="liberate-push-") as tmp:
        tmp_dir = Path(tmp).resolve()
        if os.name == "posix":
            os.chmod(tmp_dir, 0o700)
        tmp_zip = tmp_dir / "penfield-bundle.zip"
        bstats = build_bundle(
            vdir,
            tmp_zip,
            restrict_ids=restrict_ids,
            restrict_paths=restrict_paths,
            include_raw=include_raw_conversations,
            skip_if_empty=True,
            content_overrides=content_overrides,
        )
        if bstats.memories == 0:
            raise ValueError(
                "No distilled memories or native context items found in vault "
                f"({bstats.skipped_ore} raw conversations/artifacts/project docs skipped). "
                f"Run 'penfield-liberate extract {vdir}' or 'export --skill' first, or pass "
                "--include-raw-conversations."
            )
        return push_bundle_zip(
            tmp_zip,
            base_url=base_url,
            api_key=api_key,
            checkpoint_dir=eff_ckpt_dir,
            dry_run=dry_run,
            reset=reset,
            include_raw_conversations=include_raw_conversations,
            _already_private_snapshot=True,
        )
