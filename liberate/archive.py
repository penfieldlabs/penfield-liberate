"""Offline archive access: read exports from .zip archives, multi-ZIP folders, or directories.

Hardened security & resource boundaries (100% offline — zero network imports):
- Rejects symlinked export roots, symlinked .zip files inside directories, and file symlinks
  inside extracted directories (plus ``O_NOFOLLOW`` on POSIX file opens).
- Supports single `.zip` archives, single-nested `.zip` archives, multi-ZIP outer archives,
  folders containing downloaded component `.zip` files (top-level or subdirectories, alongside
  loose export files), and already-extracted directories.
- Enforces Zip-Slip path checks, compression-ratio zip-bomb guards, aggregate member-count
  and byte-size unpacking budgets, and strict ``depth = 1`` nesting caps.
- Streaming JSON iteration (``iter_json_array``): uses ``ijson`` (``[large]`` extra) with
  ``use_float=True`` for O(1)-record memory usage on 1GB+ shards, with graceful stdlib fallback.
"""

from __future__ import annotations

import fnmatch
import io
import json
import os
import re
import shutil
import tempfile
import threading
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, BinaryIO

from .schema import validate_path

_CHUNK_BYTES = 64 * 1024
DEFAULT_MAX_UNPACK_MEMBERS = 200_000
DEFAULT_MAX_UNPACK_BYTES = 20 * 1024 * 1024 * 1024  # 20 GiB
DEFAULT_MAX_JSON_BYTES = 512 * 1024 * 1024  # 512 MiB cap for non-streaming read_json()
DEFAULT_MAX_COMPRESSION_RATIO = 500.0
_ZIP_RATIO_MIN_UNCOMPRESSED = 1_048_576  # 1 MiB floor for ratio bomb check
_JUNK_BASENAMES = frozenset({".ds_store", "thumbs.db", "desktop.ini"})

DOWNLOAD_MANIFEST_GUIDANCE = (
    "Files linked by a download manifest cannot be fetched automatically from the CLI. "
    "Save all ZIP files from your Claude export in one folder and point penfield-liberate "
    "at that folder."
)

_MEDIA_EXTENSIONS = frozenset(
    {
        ".dat",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".heic",
        ".svg",
        ".mp3",
        ".m4a",
        ".wav",
        ".ogg",
        ".mp4",
        ".mov",
        ".webm",
        ".pdf",
    }
)

_MANIFEST_COMPONENT_KEYS = (
    "conversations",
    "projects",
    "design_chats",
    "claude_code_cloud",
    "artifacts",
    "light_metadata",
    "reflections",
    "users",
    "media",
    "attachments",
    "components",
)
_MANIFEST_EXPLICIT_LIST_KEYS = (
    "data_files",
    "exports",
    "batches",
    "downloads",
    "download_urls",
    "export_urls",
    "urls",
    "archives",
    "parts",
)
_NON_MANIFEST_RECORD_KEYS = frozenset(
    {
        "chat_messages",
        "mapping",
        "docs",
        "prompt_template",
        "custom_instructions",
        "conversations_memory",
        "project_memories",
        "contentBlocks",
        "normalized_name",
        "mime_type",
        "visibility",
        "uuid",
        "description",
        "is_private",
        "is_starter_project",
        "creator",
        "account_uuid",
    }
)
_MINIMAL_TOP_URL_MANIFEST_KEYS = frozenset(
    {
        "url",
        "filename",
        "file_name",
        "name",
        "category",
        "version",
        "created_at",
        "instructions",
        "total_files",
    }
)
_COMPONENT_ZIP_RE = re.compile(
    r"^(?:"
    r"conversations|projects|design_chats|claude_code_cloud|memories|"
    r"light_metadata|reflections|frames|artifacts|users|user_settings|"
    r"group_chats|library_files|export|data"
    r")(?:[-_][0-9a-zA-Z._-]+)?\.zip$",
    re.IGNORECASE,
)


def _is_junk_archive_entry(path_str: str) -> bool:
    """True for OS metadata/junk entries (__MACOSX/, .DS_Store, AppleDouble ._*)."""
    norm = path_str.replace("\\", "/").lstrip("/")
    parts = [p for p in norm.split("/") if p]
    if not parts:
        return True
    if any(p == "__MACOSX" for p in parts):
        return True
    base = parts[-1]
    return base.startswith("._") or base.lower() in _JUNK_BASENAMES


def _has_manifest_download_urls(data: Any) -> bool:
    """Return True if *data* looks like a download-link manifest JSON object.

    Requires explicit manifest structure (``data_files``, ``exports``, ``batches``,
    ``downloads``, ``download_urls``, ``export_urls``, ``urls``, ``archives``, ``parts``,
    explicit ``export_url`` / ``download_url``, or a top-level URL list) so non-manifest
    exports (``projects.json``, ``artifacts.json``, ``library_files.json``, ``group_chats.json``,
    ``design_chats/*.json``) containing generic ``url``/``href`` fields are NEVER misclassified.
    """

    def _is_non_manifest_record(obj: dict[str, Any]) -> bool:
        if _NON_MANIFEST_RECORD_KEYS.intersection(obj.keys()):
            return True
        if "messages" in obj and ("role" in obj or "id" in obj or "uuid" in obj):
            return True
        return "chats" in obj and isinstance(obj.get("chats"), list)

    def _is_url(val: Any) -> bool:
        return isinstance(val, str) and "://" in val.strip()

    def _scan(node: Any, *, allow_generic_url: bool, depth: int = 0) -> bool:
        if depth > 4:
            return False
        if isinstance(node, str):
            return _is_url(node)
        if isinstance(node, list):
            for item in node:
                if isinstance(item, dict) and _is_non_manifest_record(item):
                    continue
                if _scan(item, allow_generic_url=allow_generic_url, depth=depth + 1):
                    return True
            return False
        if isinstance(node, dict):
            if _is_non_manifest_record(node):
                return False
            url_keys = (
                ("export_url", "download_url", "url", "href")
                if allow_generic_url
                else ("export_url", "download_url")
            )
            if any(_is_url(node.get(uk)) for uk in url_keys):
                return True
            for list_key in _MANIFEST_EXPLICIT_LIST_KEYS:
                val = node.get(list_key)
                if isinstance(val, (list, dict)) and _scan(
                    val, allow_generic_url=True, depth=depth + 1
                ):
                    return True
            if isinstance(node.get("files"), list) and _scan(
                node["files"], allow_generic_url=False, depth=depth + 1
            ):
                return True
            for comp_key in _MANIFEST_COMPONENT_KEYS:
                val = node.get(comp_key)
                if isinstance(val, (list, dict)) and _scan(
                    val, allow_generic_url=False, depth=depth + 1
                ):
                    return True
        return False

    if isinstance(data, dict):
        if _is_non_manifest_record(data):
            return False
        if any(_is_url(data.get(k)) for k in ("export_url", "download_url")):
            return True
        if _is_url(data.get("url")) and set(data.keys()) <= _MINIMAL_TOP_URL_MANIFEST_KEYS:
            return True
        for list_key in _MANIFEST_EXPLICIT_LIST_KEYS:
            val = data.get(list_key)
            if isinstance(val, (list, dict)) and _scan(val, allow_generic_url=True, depth=1):
                return True
        if isinstance(data.get("files"), list) and _scan(
            data["files"], allow_generic_url=False, depth=1
        ):
            return True
        for comp_key in _MANIFEST_COMPONENT_KEYS:
            val = data.get(comp_key)
            if isinstance(val, (list, dict)) and _scan(val, allow_generic_url=False, depth=1):
                return True
        return False

    if isinstance(data, list) and data:
        if all(isinstance(x, str) for x in data):
            return any(_is_url(x) for x in data)
        if all(isinstance(x, dict) and not _is_non_manifest_record(x) for x in data):
            return any(_is_url(x.get("export_url")) or _is_url(x.get("download_url")) for x in data)
    return False


def is_download_manifest(path: str | Path) -> bool:
    """Return True if *path* is a JSON file containing export download link(s)."""
    p = Path(path)
    if p.is_symlink() or not p.is_file() or p.suffix.lower() != ".json":
        return False
    try:
        if p.stat().st_size > 2 * 1024 * 1024:
            return False
        data = json.loads(p.read_text(encoding="utf-8-sig"))
    except Exception:  # noqa: BLE001
        return False
    return _has_manifest_download_urls(data)


def _is_zip_download_manifest_entry(zf: zipfile.ZipFile, info: zipfile.ZipInfo) -> bool:
    """Return True if ZIP entry *info* is a co-located ``manifest*.json`` download manifest."""
    base = info.filename.rsplit("/", 1)[-1].lower()
    if not (base.startswith("manifest") and base.endswith(".json")):
        return False
    if info.file_size > 2 * 1024 * 1024:
        return False
    if (
        info.compress_size > 0
        and info.file_size > _ZIP_RATIO_MIN_UNCOMPRESSED
        and info.file_size / info.compress_size > DEFAULT_MAX_COMPRESSION_RATIO
    ):
        return False
    try:
        with zf.open(info) as fh:
            raw = fh.read(2 * 1024 * 1024 + 1)
        if len(raw) > 2 * 1024 * 1024:
            return False
        data = json.loads(raw.decode("utf-8-sig"))
    except Exception:  # noqa: BLE001
        return False
    return _has_manifest_download_urls(data)


def _is_component_export_zip_name(path_str: str) -> bool:
    """Return True if *path_str*'s basename matches a known export-component ZIP name."""
    base = path_str.replace("\\", "/").rsplit("/", 1)[-1]
    return bool(_COMPONENT_ZIP_RE.match(base))


def _is_zip_symlink(info: zipfile.ZipInfo) -> bool:
    return ((info.external_attr >> 16) & 0o170000) == 0o120000


def _safe_unpack_zip(
    zip_path: Path,
    dest_dir: Path,
    *,
    budget_state: dict[str, int],
    max_members: int = DEFAULT_MAX_UNPACK_MEMBERS,
    max_bytes: int = DEFAULT_MAX_UNPACK_BYTES,
    max_ratio: float = DEFAULT_MAX_COMPRESSION_RATIO,
) -> None:
    """Safely unpack *zip_path* into *dest_dir* with Zip-Slip, symlink, and zip-bomb checks."""
    dest_resolved = dest_dir.resolve()
    dup_counter = 0
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir() or _is_zip_symlink(info):
                continue
            budget_state["members"] += 1
            if budget_state["members"] > max_members:
                raise ValueError(f"Archive exceeds maximum member limit ({max_members}).")
            norm = info.filename.replace("\\", "/").lstrip("/")
            if not norm or _is_junk_archive_entry(norm) or not validate_path(norm):
                continue
            rel = Path(norm)
            if rel.is_absolute() or ".." in rel.parts:
                continue
            if (
                info.compress_size > 0
                and info.file_size > _ZIP_RATIO_MIN_UNCOMPRESSED
                and info.file_size / info.compress_size > max_ratio
            ):
                raise ValueError(
                    f"Suspicious compression ratio on archive member {norm!r} (zip-bomb guard)."
                )
            target = (dest_dir / rel).resolve()
            try:
                target.relative_to(dest_resolved)
            except ValueError:
                continue
            if target.exists():
                dup_counter += 1
                target = (dest_dir / f"dup-{dup_counter:03d}" / rel).resolve()
                try:
                    target.relative_to(dest_resolved)
                except ValueError:
                    continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as dst:
                while True:
                    chunk = src.read(_CHUNK_BYTES)
                    if not chunk:
                        break
                    budget_state["bytes"] += len(chunk)
                    if budget_state["bytes"] > max_bytes:
                        raise ValueError(
                            f"Unpacked archive exceeds byte budget ({max_bytes} bytes)."
                        )
                    dst.write(chunk)


_MATERIALIZED_DEPTH1_PATHS: set[Path] = set()
_MATERIALIZED_LOCK = threading.Lock()


def _has_root_conversations_json(names: list[str]) -> bool:
    for n in names:
        base = n.rsplit("/", 1)[-1].lower()
        if base == "conversations.json" or fnmatch.fnmatch(base, "conversations-*.json"):
            return True
    return False


def _select_unpackable_zip_infos(
    member_infos: list[zipfile.ZipInfo],
) -> list[zipfile.ZipInfo]:
    """Select nested ZIP entries to unpack, without ever unpacking ordinary ZIP attachments.

    - If loose ``conversations.json`` / ``conversations-*.json`` is ALREADY present in the
      container, unpack ONLY recognized export-component ZIPs (e.g. ``projects-000.zip``) so
      ordinary user ZIP attachments inside a flat export are never extracted into the vault.
    - Otherwise (no loose ``conversations*.json``), unpack all ``.zip`` entries (component
      export bundles or single nested archives).
    """
    names = [info.filename for info in member_infos]
    zip_infos = [info for info in member_infos if info.filename.lower().endswith(".zip")]
    if not zip_infos:
        return []
    if _has_root_conversations_json(names):
        return [info for info in zip_infos if _is_component_export_zip_name(info.filename)]
    return zip_infos


def _dir_has_zip_files(dir_path: Path) -> bool:
    """Return True if *dir_path* has unpackable export .zip files (or a symlinked .zip)."""
    root_resolved = dir_path.resolve()
    all_names: list[str] = []
    candidate_zips: list[str] = []
    for cur_root, dirs, files in os.walk(root_resolved, followlinks=False):
        cur_path = Path(cur_root)
        dirs[:] = sorted(d for d in dirs if d != "__MACOSX" and not (cur_path / d).is_symlink())
        for fname in sorted(files):
            if fname.startswith("._") or fname.lower() in _JUNK_BASENAMES:
                continue
            fpath = cur_path / fname
            if fpath.is_symlink():
                if fname.lower().endswith(".zip"):
                    return True
                continue
            if not fpath.is_file():
                continue
            rel = fpath.relative_to(root_resolved).as_posix()
            all_names.append(rel)
            if fname.lower().endswith(".zip") and zipfile.is_zipfile(fpath):
                candidate_zips.append(rel)
    if not candidate_zips:
        return False
    if _has_root_conversations_json(all_names):
        return any(_is_component_export_zip_name(z) for z in candidate_zips)
    return True


def _zip_has_nested_zips(zip_path: Path) -> bool:
    """Return True if *zip_path* should be materialized as a nested or multi-ZIP outer archive."""
    try:
        with zipfile.ZipFile(zip_path) as zf:
            infos = zf.infolist()
            if len(infos) > DEFAULT_MAX_UNPACK_MEMBERS:
                return False
            member_infos = [
                info
                for info in infos
                if not info.is_dir()
                and not _is_zip_symlink(info)
                and not _is_junk_archive_entry(info.filename)
                and not _is_zip_download_manifest_entry(zf, info)
            ]
            return bool(_select_unpackable_zip_infos(member_infos))
    except Exception:  # noqa: BLE001
        return False


def _copy_file_bounded(
    src_path: Path,
    dst_path: Path,
    *,
    budget_state: dict[str, int],
    max_members: int = DEFAULT_MAX_UNPACK_MEMBERS,
    max_bytes: int = DEFAULT_MAX_UNPACK_BYTES,
) -> None:
    """Stream-copy *src_path* to *dst_path* enforcing aggregate member and byte budgets."""
    budget_state["members"] += 1
    if budget_state["members"] > max_members:
        raise ValueError(f"Archive exceeds maximum member limit ({max_members}).")
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with open(src_path, "rb") as src, open(dst_path, "wb") as dst:
        while True:
            chunk = src.read(_CHUNK_BYTES)
            if not chunk:
                break
            budget_state["bytes"] += len(chunk)
            if budget_state["bytes"] > max_bytes:
                raise ValueError(f"Unpacked archive exceeds byte budget ({max_bytes} bytes).")
            dst.write(chunk)


class Archive:
    """Unified offline read-only handle over a .zip export, multi-ZIP folder, or directory."""

    def __init__(
        self,
        path: str | Path,
        *,
        max_unpack_bytes: int = DEFAULT_MAX_UNPACK_BYTES,
    ):
        self.path = Path(path)
        self._zip: zipfile.ZipFile | None = None
        self._root_dir: Path | None = None
        self._temp_dir: Path | None = None
        self._materialized_path: Path | None = None
        self._names: list[str] = []
        self._max_unpack_bytes = max_unpack_bytes
        self._zip_read_bytes = 0

        if self.path.is_symlink():
            raise ValueError(f"Refusing symlinked export path: {self.path}")

        with _MATERIALIZED_LOCK:
            start_depth = 1 if self.path.resolve() in _MATERIALIZED_DEPTH1_PATHS else 0

        if self.path.is_file() and zipfile.is_zipfile(self.path):
            self._open_zip(self.path, max_unpack_bytes=max_unpack_bytes, depth=start_depth)
        elif self.path.is_dir():
            self._open_dir(self.path, max_unpack_bytes=max_unpack_bytes, depth=start_depth)
        elif is_download_manifest(self.path):
            raise ValueError(DOWNLOAD_MANIFEST_GUIDANCE)
        else:
            raise ValueError(f"Not a .zip file or directory: {self.path}")

    def _register_materialized(self, path: Path) -> None:
        resolved = path.resolve()
        with _MATERIALIZED_LOCK:
            _MATERIALIZED_DEPTH1_PATHS.add(resolved)
        self._materialized_path = resolved

    def _open_zip(
        self,
        zip_path: Path,
        *,
        max_unpack_bytes: int = DEFAULT_MAX_UNPACK_BYTES,
        depth: int = 0,
    ) -> None:
        zf = zipfile.ZipFile(zip_path)
        try:
            infos = zf.infolist()
            if len(infos) > DEFAULT_MAX_UNPACK_MEMBERS:
                raise ValueError(
                    f"Archive exceeds maximum member limit ({DEFAULT_MAX_UNPACK_MEMBERS})."
                )
            member_infos = [
                info
                for info in infos
                if not info.is_dir()
                and not _is_zip_symlink(info)
                and not _is_junk_archive_entry(info.filename)
                and not _is_zip_download_manifest_entry(zf, info)
            ]
        except BaseException:
            zf.close()
            self.close()
            raise

        # 1. Transparently unwrap a single nested .zip (depth cap = 1) with unified byte/ratio caps.
        if (
            depth == 0
            and len(member_infos) == 1
            and member_infos[0].filename.lower().endswith(".zip")
        ):
            info = member_infos[0]
            if (
                info.file_size > _ZIP_RATIO_MIN_UNCOMPRESSED
                and info.file_size / max(info.compress_size, 1) > DEFAULT_MAX_COMPRESSION_RATIO
            ):
                zf.close()
                raise ValueError(
                    f"Suspicious compression ratio on nested archive {info.filename!r} "
                    "(zip-bomb guard)."
                )
            if info.file_size > max_unpack_bytes:
                zf.close()
                raise ValueError(f"Nested archive exceeds byte budget ({max_unpack_bytes} bytes).")
            parent_tmp = str(self._temp_dir) if self._temp_dir is not None else None
            nested_dir = Path(tempfile.mkdtemp(prefix="liberate-nested-", dir=parent_tmp))
            os.chmod(nested_dir, 0o700)
            owns_temp = self._temp_dir is None
            if owns_temp:
                self._temp_dir = nested_dir
            inner_dest = nested_dir / "inner.zip"
            written = 0
            try:
                with zf.open(info) as src, open(inner_dest, "wb") as dst:
                    while True:
                        chunk = src.read(_CHUNK_BYTES)
                        if not chunk:
                            break
                        written += len(chunk)
                        if written > max_unpack_bytes:
                            raise ValueError(
                                f"Nested archive exceeds byte budget ({max_unpack_bytes} bytes)."
                            )
                        dst.write(chunk)
            except BaseException:
                zf.close()
                self.close()
                raise
            if zipfile.is_zipfile(inner_dest):
                zf.close()
                self._register_materialized(inner_dest)
                remaining_bytes = max(0, max_unpack_bytes - written)
                self._max_unpack_bytes = remaining_bytes
                try:
                    self._open_zip(inner_dest, max_unpack_bytes=remaining_bytes, depth=1)
                except BaseException:
                    self.close()
                    raise
                return
            shutil.rmtree(nested_dir, ignore_errors=True)
            if owns_temp:
                self._temp_dir = None

        # 2. Unpack multi-ZIP outer archive (or mixed loose JSON + component ZIPs) at depth=0,
        #    reading every entry by individual ZipInfo and charging ONE unified budget_state.
        zip_infos = _select_unpackable_zip_infos(member_infos) if depth == 0 else []
        if depth == 0 and zip_infos:
            zip_info_ids = {id(info) for info in zip_infos}
            loose_infos = [info for info in member_infos if id(info) not in zip_info_ids]
            parent_tmp = str(self._temp_dir) if self._temp_dir is not None else None
            merged_dir = Path(tempfile.mkdtemp(prefix="liberate-merged-", dir=parent_tmp))
            os.chmod(merged_dir, 0o700)
            owns_temp = self._temp_dir is None
            if owns_temp:
                self._temp_dir = merged_dir
            merged_resolved = merged_dir.resolve()
            budget_state = {"members": 0, "bytes": 0}
            unpacked_any_zip = False
            try:
                for idx, info in enumerate(zip_infos, 1):
                    budget_state["members"] += 1
                    if budget_state["members"] > DEFAULT_MAX_UNPACK_MEMBERS:
                        raise ValueError(
                            f"Archive exceeds maximum member limit ({DEFAULT_MAX_UNPACK_MEMBERS})."
                        )
                    if (
                        info.file_size > _ZIP_RATIO_MIN_UNCOMPRESSED
                        and info.file_size / max(info.compress_size, 1)
                        > DEFAULT_MAX_COMPRESSION_RATIO
                    ):
                        raise ValueError(
                            f"Suspicious compression ratio on nested archive {info.filename!r} "
                            "(zip-bomb guard)."
                        )
                    if budget_state["bytes"] + info.file_size > max_unpack_bytes:
                        raise ValueError(
                            f"Nested archive exceeds byte budget ({max_unpack_bytes} bytes)."
                        )
                    tmp_inner = merged_dir / f".staging-{idx:03d}.zip"
                    with zf.open(info) as src, open(tmp_inner, "wb") as dst:
                        while True:
                            chunk = src.read(_CHUNK_BYTES)
                            if not chunk:
                                break
                            budget_state["bytes"] += len(chunk)
                            if budget_state["bytes"] > max_unpack_bytes:
                                raise ValueError(
                                    f"Nested archive exceeds byte budget "
                                    f"({max_unpack_bytes} bytes)."
                                )
                            dst.write(chunk)
                    if zipfile.is_zipfile(tmp_inner):
                        part_dir = merged_dir / f"part-{idx:03d}"
                        part_dir.mkdir(parents=True, exist_ok=True)
                        _safe_unpack_zip(
                            tmp_inner,
                            part_dir,
                            budget_state=budget_state,
                            max_members=DEFAULT_MAX_UNPACK_MEMBERS,
                            max_bytes=max_unpack_bytes,
                        )
                        tmp_inner.unlink(missing_ok=True)
                        unpacked_any_zip = True
                    else:
                        tmp_inner.unlink(missing_ok=True)

                if unpacked_any_zip:
                    loose_root = (merged_dir / "loose").resolve()
                    dup_loose_idx = 0
                    for info in loose_infos:
                        norm = info.filename.replace("\\", "/").lstrip("/")
                        if not norm or _is_junk_archive_entry(norm) or not validate_path(norm):
                            continue
                        rel = Path(norm)
                        if rel.is_absolute() or ".." in rel.parts:
                            continue
                        if (
                            info.compress_size > 0
                            and info.file_size > _ZIP_RATIO_MIN_UNCOMPRESSED
                            and info.file_size / info.compress_size > DEFAULT_MAX_COMPRESSION_RATIO
                        ):
                            raise ValueError(
                                f"Suspicious compression ratio on archive member {norm!r} "
                                "(zip-bomb guard)."
                            )
                        budget_state["members"] += 1
                        if budget_state["members"] > DEFAULT_MAX_UNPACK_MEMBERS:
                            raise ValueError(
                                f"Archive exceeds maximum member limit "
                                f"({DEFAULT_MAX_UNPACK_MEMBERS})."
                            )
                        target = (loose_root / rel).resolve()
                        try:
                            target.relative_to(merged_resolved)
                            target.relative_to(loose_root)
                        except ValueError:
                            continue
                        if target.exists():
                            dup_loose_idx += 1
                            target = (merged_dir / f"loose-dup-{dup_loose_idx:03d}" / rel).resolve()
                            try:
                                target.relative_to(merged_resolved)
                            except ValueError:
                                continue
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with zf.open(info) as src, open(target, "wb") as dst:
                            while True:
                                chunk = src.read(_CHUNK_BYTES)
                                if not chunk:
                                    break
                                budget_state["bytes"] += len(chunk)
                                if budget_state["bytes"] > max_unpack_bytes:
                                    raise ValueError(
                                        f"Unpacked archive exceeds byte budget "
                                        f"({max_unpack_bytes} bytes)."
                                    )
                                dst.write(chunk)
                        if target.suffix.lower() == ".json" and is_download_manifest(target):
                            target.unlink(missing_ok=True)
            except BaseException:
                zf.close()
                self.close()
                raise

            if unpacked_any_zip:
                zf.close()
                self._register_materialized(merged_dir)
                try:
                    self._open_dir(merged_dir, max_unpack_bytes=max_unpack_bytes, depth=1)
                except BaseException:
                    self.close()
                    raise
                return

            shutil.rmtree(merged_dir, ignore_errors=True)
            if owns_temp:
                self._temp_dir = None

        seen_flat: set[str] = set()
        names: list[str] = []
        for info in member_infos:
            if info.filename in seen_flat:
                zf.close()
                self.close()
                raise ValueError(f"Duplicate archive member name: {info.filename!r}")
            seen_flat.add(info.filename)
            names.append(info.filename)

        self._zip = zf
        self._names = names

    def _open_dir(
        self,
        dir_path: Path,
        *,
        max_unpack_bytes: int = DEFAULT_MAX_UNPACK_BYTES,
        depth: int = 0,
    ) -> None:
        if dir_path.is_symlink():
            raise ValueError(f"Refusing symlinked export directory: {dir_path}")
        root_resolved = dir_path.resolve()
        all_files: list[tuple[Path, str]] = []
        for cur_root, dirs, files in os.walk(root_resolved, followlinks=False):
            cur_path = Path(cur_root)
            dirs[:] = sorted(d for d in dirs if d != "__MACOSX" and not (cur_path / d).is_symlink())
            for fname in sorted(files):
                if fname.startswith("._") or fname.lower() in _JUNK_BASENAMES:
                    continue
                fpath = cur_path / fname
                rel_posix = fpath.relative_to(root_resolved).as_posix()
                if _is_junk_archive_entry(rel_posix):
                    continue
                if fpath.is_symlink():
                    if fname.lower().endswith(".zip"):
                        raise ValueError(f"Refusing symlinked archive file: {rel_posix}")
                    continue
                if not fpath.is_file():
                    continue
                try:
                    resolved = fpath.resolve()
                    resolved.relative_to(root_resolved)
                except (OSError, ValueError):
                    continue
                all_files.append((fpath, rel_posix))

        has_loose_convs = _has_root_conversations_json([rel for _, rel in all_files])
        zip_files: list[tuple[Path, str]] = []
        other_files: list[tuple[Path, str]] = []
        for fpath, rel_posix in all_files:
            is_unpackable_zip = (
                depth == 0
                and fpath.suffix.lower() == ".zip"
                and zipfile.is_zipfile(fpath)
                and (not has_loose_convs or _is_component_export_zip_name(rel_posix))
            )
            if is_unpackable_zip:
                zip_files.append((fpath, rel_posix))
            else:
                other_files.append((fpath, rel_posix))

        if depth == 0 and zip_files:
            parent_tmp = str(self._temp_dir) if self._temp_dir is not None else None
            merged_dir = Path(tempfile.mkdtemp(prefix="liberate-merged-", dir=parent_tmp))
            os.chmod(merged_dir, 0o700)
            owns_temp = self._temp_dir is None
            if owns_temp:
                self._temp_dir = merged_dir
            budget_state = {"members": 0, "bytes": 0}
            try:
                for idx, (zpath, _rel) in enumerate(zip_files, 1):
                    part_dir = merged_dir / f"part-{idx:03d}"
                    part_dir.mkdir(parents=True, exist_ok=True)
                    _safe_unpack_zip(
                        zpath,
                        part_dir,
                        budget_state=budget_state,
                        max_members=DEFAULT_MAX_UNPACK_MEMBERS,
                        max_bytes=max_unpack_bytes,
                    )
                loose_root = merged_dir / "loose"
                for opath, rel_posix in other_files:
                    if opath.suffix.lower() == ".json" and is_download_manifest(opath):
                        continue
                    _copy_file_bounded(
                        opath,
                        loose_root / rel_posix,
                        budget_state=budget_state,
                        max_members=DEFAULT_MAX_UNPACK_MEMBERS,
                        max_bytes=max_unpack_bytes,
                    )
            except BaseException:
                self.close()
                raise
            self._register_materialized(merged_dir)
            try:
                self._open_dir(merged_dir, max_unpack_bytes=max_unpack_bytes, depth=1)
            except BaseException:
                self.close()
                raise
            return

        self._root_dir = root_resolved
        self._names = [
            rel_posix
            for fpath, rel_posix in other_files
            if not (
                fpath.name.lower().startswith("manifest")
                and fpath.suffix.lower() == ".json"
                and is_download_manifest(fpath)
            )
        ]

    @property
    def local_path(self) -> Path:
        """Resolved local .zip file or directory path for reuse without re-unpacking."""
        if self._zip is not None and self._zip.filename:
            return Path(self._zip.filename)
        if self._root_dir is not None:
            return self._root_dir
        return self.path

    # context manager -------------------------------------------------
    def __enter__(self) -> Archive:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        if self._zip is not None:
            self._zip.close()
            self._zip = None
        if self._materialized_path is not None:
            with _MATERIALIZED_LOCK:
                _MATERIALIZED_DEPTH1_PATHS.discard(self._materialized_path)
            self._materialized_path = None
        if self._temp_dir is not None and self._temp_dir.exists():
            shutil.rmtree(self._temp_dir, ignore_errors=True)
            self._temp_dir = None

    # lookup ----------------------------------------------------------
    def names(self) -> list[str]:
        return list(self._names)

    def find(self, basename: str) -> list[str]:
        """All archive paths whose final path component equals ``basename``."""
        return sorted(n for n in self._names if n.rsplit("/", 1)[-1] == basename)

    def find_glob(self, pattern: str) -> list[str]:
        """All archive paths whose basename matches a glob (e.g. ``conversations-*.json``)."""
        return sorted(n for n in self._names if fnmatch.fnmatch(n.rsplit("/", 1)[-1], pattern))

    def has_dir(self, name: str) -> bool:
        """True if any file lives under a directory named ``name``."""
        needle = f"/{name}/"
        return any(needle in f"/{n}" for n in self._names)

    def find_under_dir(self, dirname: str, pattern: str = "*") -> list[str]:
        seg = f"/{dirname}/"
        return sorted(
            n
            for n in self._names
            if seg in f"/{n}" and fnmatch.fnmatch(n.rsplit("/", 1)[-1], pattern)
        )

    def _safe_disk_path(self, name: str) -> Path:
        assert self._root_dir is not None
        candidate = self._root_dir / name
        if candidate.is_symlink():
            raise ValueError(f"Refusing to read symlinked archive entry: {name}")
        resolved = candidate.resolve()
        resolved.relative_to(self._root_dir)
        return candidate

    def file_size(self, name: str) -> int:
        """Return byte size of archive member *name* without reading its content."""
        if self._zip is not None:
            return self._zip.getinfo(name).file_size
        return self._safe_disk_path(name).stat().st_size

    # read & stream ---------------------------------------------------
    @contextmanager
    def open_binary(self, name: str) -> Iterator[BinaryIO]:
        """Stream bytes of *name* directly from ZIP or disk with decompression safety caps."""
        if self._zip is not None:
            info = self._zip.getinfo(name)
            if (
                info.file_size > _ZIP_RATIO_MIN_UNCOMPRESSED
                and info.file_size / max(info.compress_size, 1) > DEFAULT_MAX_COMPRESSION_RATIO
            ):
                raise ValueError(
                    f"Suspicious compression ratio on archive member {name!r} (zip-bomb guard)."
                )
            if info.file_size > self._max_unpack_bytes:
                raise ValueError(
                    f"Archive member {name!r} exceeds byte budget ({self._max_unpack_bytes} bytes)."
                )
            with self._zip.open(info, "r") as fh:
                yield _BoundedStream(fh, self)  # type: ignore[misc]
        else:
            disk_path = self._safe_disk_path(name)
            flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(str(disk_path), flags)
            with os.fdopen(fd, "rb") as fh:
                yield fh

    def read(self, name: str) -> bytes:
        with self.open_binary(name) as fh:
            return fh.read()

    def read_text(self, name: str) -> str:
        return self.read(name).decode("utf-8-sig")  # tolerate BOM

    def read_json(self, name: str, *, max_bytes: int = DEFAULT_MAX_JSON_BYTES) -> Any:
        try:
            fsize = self.file_size(name)
        except OSError:
            fsize = 0
        if fsize > max_bytes:
            raise ValueError(
                f"JSON file {name!r} ({fsize} bytes) exceeds non-streaming read_json cap "
                f"({max_bytes} bytes)."
            )
        with self.open_binary(name) as fh:
            limited = _ByteCapStream(fh, max_bytes, name)
            wrapper = io.TextIOWrapper(limited, encoding="utf-8-sig")  # type: ignore[type-var]
            try:
                return json.load(wrapper)
            finally:
                wrapper.detach()

    def iter_json_array(self, name: str, *, use_ijson: bool = True) -> Iterator[Any]:
        """Stream top-level items from a JSON array (or yield a single top-level dict).

        When ``ijson`` is installed (``pip install -e '.[large]'`` or
        ``pip install 'penfield-liberate[large] @ git+https://github.com/penfieldlabs/penfield-liberate.git@v0.1.0'``),
        streams array items incrementally so 1GB+ conversation shards never reside fully in RAM.
        Gracefully falls back to streaming ``json.load`` when ``ijson`` is unavailable.
        """
        first_byte = self._first_non_ws_byte(name)
        if first_byte == b"[" and use_ijson:
            try:
                import ijson
            except ImportError:
                ijson = None
            if ijson is not None:
                yielded = False
                try:
                    with self.open_binary(name) as fh:
                        head = fh.read(3)
                        stream: BinaryIO = (
                            fh if head == b"\xef\xbb\xbf" else _PrependStream(head, fh)  # type: ignore[assignment]
                        )
                        for item in ijson.items(stream, "item", use_float=True):
                            yielded = True
                            yield item
                    return
                except Exception as exc:
                    msg = str(exc).lower()
                    is_int_overflow = (
                        not yielded
                        and ("overflow" in msg or "integer" in msg)
                        and type(exc).__module__.startswith("ijson")
                    )
                    if not is_int_overflow:
                        raise

        data = self.read_json(name)
        if isinstance(data, list):
            yield from data
        elif isinstance(data, dict):
            yield data
        else:
            raise TypeError(f"Expected JSON array or object in {name}, got {type(data).__name__}")

    def _first_non_ws_byte(self, name: str) -> bytes:
        with self.open_binary(name) as fh:
            read_total = 0
            first_chunk = True
            while read_total < 65536:
                chunk = fh.read(1024)
                if not chunk:
                    return b""
                read_total += len(chunk)
                if first_chunk:
                    first_chunk = False
                    if chunk.startswith(b"\xef\xbb\xbf"):
                        chunk = chunk[3:]
                stripped = chunk.lstrip()
                if stripped:
                    return stripped[:1]
        return b""

    def peek(self, name: str, n: int = 65536) -> str:
        """First ``n`` bytes decoded leniently — for cheap format detection."""
        with self.open_binary(name) as fh:
            return fh.read(n).decode("utf-8", "ignore")


class FileTooLargeError(ValueError):
    """Raised when a JSON export file exceeds the non-streaming RAM cap without ``ijson``."""


class _ByteCapStream:
    """Per-file byte cap wrapper for non-streaming JSON reads."""

    def __init__(self, inner: Any, max_bytes: int, name: str) -> None:
        self._inner = inner
        self._max_bytes = max_bytes
        self._name = name
        self._seen = 0

    def _charge(self, data: bytes) -> bytes:
        self._seen += len(data)
        if self._seen > self._max_bytes:
            raise FileTooLargeError(
                f"JSON file {self._name!r} exceeded non-streaming read_json cap "
                f"({self._max_bytes} bytes)."
            )
        return data

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            chunks: list[bytes] = []
            while True:
                chunk = self._inner.read(_CHUNK_BYTES)
                if not chunk:
                    break
                chunks.append(self._charge(chunk))
            return b"".join(chunks)
        return self._charge(self._inner.read(size))

    def read1(self, size: int = -1) -> bytes:
        return self.read(size)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return False

    def writable(self) -> bool:
        return False

    def flush(self) -> None:
        pass

    @property
    def closed(self) -> bool:
        return bool(getattr(self._inner, "closed", False))

    def close(self) -> None:
        self._inner.close()


class _BoundedStream:
    """Streaming ZIP reader wrapper enforcing aggregate uncompressed byte budget."""

    def __init__(self, inner: Any, archive: Archive) -> None:
        self._inner = inner
        self._archive = archive

    def _charge(self, data: bytes) -> bytes:
        self._archive._zip_read_bytes += len(data)
        if self._archive._zip_read_bytes > self._archive._max_unpack_bytes:
            raise ValueError(
                f"Archive decompression exceeded byte budget ({self._archive._max_unpack_bytes}B)."
            )
        return data

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            chunks: list[bytes] = []
            while True:
                chunk = self._inner.read(_CHUNK_BYTES)
                if not chunk:
                    break
                chunks.append(self._charge(chunk))
            return b"".join(chunks)
        return self._charge(self._inner.read(size))

    def read1(self, size: int = -1) -> bytes:
        return self.read(size)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return False

    def writable(self) -> bool:
        return False

    def flush(self) -> None:
        pass

    @property
    def closed(self) -> bool:
        return bool(getattr(self._inner, "closed", False))

    def close(self) -> None:
        self._inner.close()


class _PrependStream:
    """Lightweight binary reader prepending a tiny peeked prefix to an underlying stream."""

    def __init__(self, prefix: bytes, inner: BinaryIO) -> None:
        self._prefix = prefix
        self._inner = inner

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            out = self._prefix + self._inner.read()
            self._prefix = b""
            return out
        if not self._prefix:
            return self._inner.read(size)
        if len(self._prefix) >= size:
            out = self._prefix[:size]
            self._prefix = self._prefix[size:]
            return out
        need = size - len(self._prefix)
        out = self._prefix + self._inner.read(need)
        self._prefix = b""
        return out


@contextmanager
def materialize_export(path: str | Path) -> Iterator[Path]:
    """Resolve *path* to a local .zip or directory, unpacking multi-ZIP containers AT MOST ONCE."""
    p = Path(path)
    if p.is_symlink():
        raise ValueError(f"Refusing symlinked export path: {p}")
    if is_download_manifest(p):
        raise ValueError(DOWNLOAD_MANIFEST_GUIDANCE)
    needs_materialize = (p.is_dir() and _dir_has_zip_files(p)) or (
        p.is_file() and zipfile.is_zipfile(p) and _zip_has_nested_zips(p)
    )
    if not needs_materialize:
        yield p
        return
    with Archive(p) as ar:
        yield ar.local_path


def catalog_archive_media(
    ar: Archive,
    *,
    exclude_media_refs: set[str] | None = None,
    exclude_conv_ids: set[str] | None = None,
    excluded_refs_out: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Catalog multimedia assets in *ar* without reading binary file contents into RAM."""
    entries: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    asset_names: dict[str, str] = {}
    for name in ar.find("conversation_asset_file_names.json"):
        try:
            mapping = ar.read_json(name)
            if isinstance(mapping, dict):
                for k, v in mapping.items():
                    if isinstance(k, str) and isinstance(v, str):
                        asset_names[k] = v
        except Exception:  # noqa: BLE001
            continue

    from .parsers.base import parse_dnr_flag

    excluded_asset_ids: set[str] = set()
    excluded_asset_names: set[str] = set()
    excluded_cids: set[str] = {
        c.strip() for c in (exclude_conv_ids or ()) if isinstance(c, str) and c.strip()
    }

    def _add_excluded_ref(ref: str) -> None:
        raw = ref.strip()
        if not raw:
            return
        variants = [raw]
        if "://" in raw:
            tail = raw.split("://", 1)[1].strip("/")
            if tail:
                variants.append(tail)
        for v in list(variants):
            base_v = v.rsplit("/", 1)[-1]
            if base_v and base_v not in variants:
                variants.append(base_v)
            stem_v = Path(base_v).stem
            if stem_v and stem_v not in variants:
                variants.append(stem_v)
        for v in variants:
            excluded_asset_ids.add(v)
            excluded_asset_ids.add(v.lower())
            excluded_asset_names.add(v)
            excluded_asset_names.add(v.lower())
            mapped = asset_names.get(v)
            if mapped:
                excluded_asset_names.add(mapped)
                excluded_asset_names.add(mapped.lower())

    for ref in exclude_media_refs or ():
        if isinstance(ref, str) and ref.strip():
            _add_excluded_ref(ref)

    # Pass 1 (order-independent): load all library_files.json rows and collect ALL exclusions
    # (explicit DNR flags, initiating_conversation_id belonging to an excluded DNR conversation,
    # or pre-excluded conversation attachment refs) BEFORE emitting any surviving library entry.
    parsed_lib_rows: list[tuple[str, dict[str, Any], str, str | None, str]] = []
    for name in ar.find("library_files.json"):
        try:
            data = ar.read_json(name)
            items = data.get("files") if isinstance(data, dict) else data
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                raw_id = item.get("id") or item.get("file_id")
                partition_key: str | None = None
                if isinstance(raw_id, dict):
                    fid = str(raw_id.get("id") or "").strip()
                    pk = raw_id.get("partition_key")
                    if isinstance(pk, str) and pk.strip():
                        partition_key = pk.strip()
                elif raw_id is not None:
                    fid = str(raw_id).strip()
                else:
                    fid = ""
                raw_name = item.get("normalized_name") or item.get("name") or item.get("filename")
                fname = (
                    raw_name.strip()
                    if isinstance(raw_name, str) and raw_name.strip()
                    else (fid or "library-file")
                )
                init_cid = (
                    item.get("initiating_conversation_id") or item.get("conversation_id") or ""
                )
                init_cid_s = str(init_cid).strip() if isinstance(init_cid, str) else ""
                is_item_excluded = (
                    parse_dnr_flag(item)[0]
                    or (bool(init_cid_s) and init_cid_s in excluded_cids)
                    or (bool(fid) and fid.lower() in excluded_asset_ids)
                    or (bool(fname) and fname.lower() in excluded_asset_names)
                )
                if is_item_excluded:
                    if fid:
                        _add_excluded_ref(fid)
                    if fname:
                        _add_excluded_ref(fname)
                    continue
                parsed_lib_rows.append((name, item, fid, partition_key, fname))
        except Exception:  # noqa: BLE001
            continue

    # Pass 2: emit only non-excluded library items (catches duplicates that appeared earlier!).
    for name, item, fid, partition_key, fname in parsed_lib_rows:
        if (fid and fid.lower() in excluded_asset_ids) or (
            fname and fname.lower() in excluded_asset_names
        ):
            continue
        key = f"library::{partition_key or ''}:{fid or fname}"
        if key in seen_keys:
            continue
        seen_keys.add(key)
        raw_size = item.get("file_size_bytes")
        if raw_size is None:
            raw_size = item.get("size")
        if raw_size is None:
            raw_size = item.get("size_bytes")
        entry: dict[str, Any] = {
            "kind": "library_file",
            "id": fid or None,
            "filename": fname,
            "file_type": item.get("mime_type") or item.get("content_type"),
            "size_bytes": raw_size,
            "source_file": name,
        }
        if partition_key:
            entry["partition_key"] = partition_key
        entries.append(entry)

    if excluded_refs_out is not None:
        excluded_refs_out.update(excluded_asset_ids)
        excluded_refs_out.update(excluded_asset_names)

    for name in ar.names():
        base = name.rsplit("/", 1)[-1]
        ext = Path(base).suffix.lower()
        if ext not in _MEDIA_EXTENSIONS:
            continue
        stem = Path(base).stem
        resolved = asset_names.get(base) or asset_names.get(stem) or base
        if (
            stem in excluded_asset_ids
            or stem.lower() in excluded_asset_ids
            or base in excluded_asset_ids
            or base.lower() in excluded_asset_ids
            or base in excluded_asset_names
            or base.lower() in excluded_asset_names
            or resolved in excluded_asset_names
            or resolved.lower() in excluded_asset_names
        ):
            continue
        key = f"archive::{name}"
        if key in seen_keys:
            continue
        seen_keys.add(key)
        try:
            size_bytes = ar.file_size(name)
        except OSError:
            size_bytes = None
        entries.append(
            {
                "kind": "archive_asset",
                "filename": resolved,
                "original_path": name,
                "extension": ext,
                "size_bytes": size_bytes,
            }
        )

    return entries
