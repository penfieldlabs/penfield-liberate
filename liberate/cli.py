"""CLI entry point (argparse — stdlib only; zero-LLM commands stay pyyaml-only).

Vault-as-Canonical-IR subcommands:
  inspect      Instant offline export summary, top threads, and LLM cost estimate
  export       Zero-LLM offline export -> local Markdown vault/ (optional --skill, --bundle)
  extract      LLM distillation (SHA256 cache, Pass-2 cross-chat linking, native context preserved)
  verify       Deterministic zero-LLM vault validator & auto-repairer (--fix, --consolidate)
  consolidate  Shorthand for verify --fix --consolidate (rebuilds INDEX + GRAPH_REPORT)
  bundle       Build penfield-bundle.zip from any local vault (including Skill-enriched vaults)
  push         Upload any local vault or penfield-bundle.zip to Penfield via OAuth / API key

Backwards-compatible top-level invocation (``penfield-liberate <export> [flags]``) is preserved.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import re
import sys
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __version__

_SUBCOMMANDS = frozenset(
    {"inspect", "export", "extract", "verify", "consolidate", "bundle", "push"}
)
_WORKSPACE_ROOT_DOCS = frozenset({"SKILL.md", "AGENTS.md", "README.md"})
_REMOVED_API_KEY_MSG = (
    "error: --api-key has been removed because command-line arguments are visible in process "
    "lists and shell history. Set PENFIELD_API_KEY, pass --api-key-file <path> (mode 0600), "
    "or use --api-key-prompt in an interactive terminal."
)
_API_KEY_ARG_REDACT_RE = re.compile(r"(--api-key)(?:=\S+|\s+\S+)?")
_ANY_FLAG_EQ_VAL_RE = re.compile(r"(--?[A-Za-z0-9][A-Za-z0-9_.-]*)=\S+")


def _sanitize_unrecognized_args(extras: list[str]) -> list[str]:
    """Return ONLY unrecognized flag names (never values after ``=`` or following value tokens)."""
    safe: list[str] = []
    skip_next_value = False
    for tok in extras:
        if tok.startswith("-") and tok != "-":
            flag_name = tok.split("=", 1)[0]
            safe.append(flag_name)
            # If the flag did not carry `=val`, the next non-flag token is likely its secret value.
            skip_next_value = "=" not in tok
        else:
            if skip_next_value:
                skip_next_value = False
                continue
            safe.append("<unexpected argument>")
    return safe or ["<unexpected argument>"]


class _SafeArgumentParser(argparse.ArgumentParser):
    """ArgumentParser with ``allow_abbrev=False`` enforced and secret-safe error formatting."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs["allow_abbrev"] = False
        super().__init__(*args, **kwargs)

    def parse_args(self, args: Any = None, namespace: Any = None) -> Any:
        ns, extras = self.parse_known_args(args, namespace)
        if extras:
            safe_extras = _sanitize_unrecognized_args(extras)
            self.error(f"unrecognized arguments: {' '.join(safe_extras)}")
        return ns

    def error(self, message: str) -> None:  # type: ignore[override]
        safe_msg = _API_KEY_ARG_REDACT_RE.sub(r"\1 <redacted>", message or "")
        safe_msg = _ANY_FLAG_EQ_VAL_RE.sub(r"\1=<redacted>", safe_msg)
        super().error(safe_msg)


def _reject_removed_api_key_flag(raw_argv: list[str]) -> None:
    """Reject ``--api-key`` / ``--api-key=...`` immediately without ever echoing its value."""
    for tok in raw_argv:
        if tok == "--":
            break
        if tok == "--api-key" or tok.startswith("--api-key="):
            raise SystemExit(_REMOVED_API_KEY_MSG)


def _resolve_penfield_api_key(args: Any) -> str | None:
    """Resolve optional Penfield API key from ``--api-key-file`` or ``--api-key-prompt``."""
    key_file = getattr(args, "api_key_file", None)
    key_prompt = bool(getattr(args, "api_key_prompt", False))
    if key_file and key_prompt:
        raise ValueError("Cannot combine --api-key-file with --api-key-prompt.")
    if key_file:
        from .util import read_api_key_file

        return read_api_key_file(key_file)
    if key_prompt:
        if not sys.stdin.isatty():
            raise ValueError(
                "Interactive API key prompt (--api-key-prompt) requires a terminal (TTY). "
                "Set PENFIELD_API_KEY or pass --api-key-file <path>."
            )
        entered = getpass.getpass("Penfield API key: ").strip()
        if not entered:
            raise ValueError("Empty API key entered.")
        return entered
    return None


def _add_source_args(p: argparse.ArgumentParser, *, required_pos: bool = False) -> None:
    p.add_argument(
        "path",
        nargs="?" if not required_pos else None,
        help="export .zip archive, folder of component .zip files, or extracted directory",
    )
    p.add_argument("--chatgpt", metavar="PATH", help="ChatGPT data export (explicit)")
    p.add_argument("--claude-export", metavar="PATH", help="Claude data export (explicit)")


def _add_filter_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--min-signal",
        type=float,
        default=None,
        help="signal threshold for LLM/--skill triage (default 0.0; archive keeps all unless set)",
    )
    p.add_argument(
        "--min-messages",
        type=int,
        default=None,
        help="min messages for LLM/--skill triage (default 2; archive keeps all unless set)",
    )
    p.add_argument("--top", type=int, default=None, help="keep only top N highest-signal chats")
    p.add_argument("--since", metavar="YYYY-MM-DD", help="only include chats on/after date")
    p.add_argument("--include-shared", action="store_true", help="include shared conversations")
    p.add_argument(
        "--include-thinking",
        action="store_true",
        help="include Claude thinking blocks as reasoning messages",
    )
    p.add_argument(
        "--include-group-chats",
        action="store_true",
        help="include group chats in LLM/--skill distillation (default: archive locally only)",
    )
    p.add_argument(
        "--include-branches",
        action="store_true",
        help=(
            "append edited/regenerated alternate branches inside a verified marker "
            "(default: active branch only)"
        ),
    )
    p.add_argument(
        "--skip-native-memory",
        action="store_true",
        help="skip Claude native memory (memories.json)",
    )
    p.add_argument(
        "--skip-projects", action="store_true", help="skip Claude projects (projects/ directory)"
    )


def _add_output_target_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "-o",
        "--output-dir",
        default=None,
        help="output directory (default ./liberated; must be fresh or matching interrupted job)",
    )
    p.add_argument(
        "--bundle",
        action="store_true",
        help=(
            "also emit a deterministic penfield-bundle.zip of distilled memories and native "
            "context (default: local vault only)"
        ),
    )
    p.add_argument(
        "--only",
        choices=["obsidian", "penfield"],
        default=None,
        help="emit only obsidian vault/ (default) OR only penfield-bundle.zip",
    )
    p.add_argument(
        "--to",
        default=None,
        help="comma-separated output targets: obsidian,penfield-bundle,penfield-api",
    )
    p.add_argument("--tag-prefix", default="", help="prefix for auto-generated tags")
    p.add_argument(
        "--init-obsidian",
        action="store_true",
        help="write .obsidian/plugins/wikilink-types/data.json",
    )
    p.add_argument(
        "--allow-remote-images",
        action="store_true",
        help=(
            "keep remote Markdown/HTML image embeds live in exported notes "
            "(default: convert remote images into plain links for offline privacy)"
        ),
    )
    p.add_argument(
        "--include-raw-conversations",
        action="store_true",
        help=(
            "opt in to including raw transcripts/artifacts/project docs in Penfield bundle/push "
            "(default: distilled memories + native context only)"
        ),
    )
    p.add_argument(
        "--allow-partial",
        action="store_true",
        help=(
            "allow completing, bundling, or pushing partial results when export shards are "
            "damaged or LLM extractions fail (never bypasses shared_conversations.json checks)"
        ),
    )


def _add_penfield_auth_args(p: argparse.ArgumentParser, *, include_flag: bool = True) -> None:
    if include_flag:
        p.add_argument("--penfield", action="store_true", help="also push into Penfield via API")
    p.add_argument(
        "--api-key-file",
        metavar="PATH",
        help="read Penfield API key from a private file (mode 0600 on POSIX; symlinks refused)",
    )
    p.add_argument(
        "--api-key-prompt",
        action="store_true",
        help="prompt for Penfield API key via getpass (interactive TTY only)",
    )
    p.add_argument(
        "--dev", action="store_true", help="target Penfield dev mirror (api-dev.penfield.app)"
    )
    p.add_argument("--api-base", help="override the Penfield API base URL")
    p.add_argument("--checkpoint-dir", help="custom checkpoint location")
    p.add_argument("--reset", action="store_true", help="clear checkpoint and start fresh")


def _add_llm_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--llm-provider",
        default="openrouter",
        choices=["openai", "openrouter", "ollama", "claude-cli"],
    )
    p.add_argument("--llm-model", help="LLM model override")
    p.add_argument("--extract-model", help="model override for extraction pass")
    p.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="parallel extraction requests (default 4)",
    )
    p.add_argument(
        "--no-cache",
        action="store_true",
        help="bypass meta/.extract-cache SHA256 disk cache",
    )
    p.add_argument(
        "--no-pass2",
        action="store_true",
        help="skip Pass-2 cross-conversation graph linking",
    )
    p.add_argument(
        "--max-calls",
        type=int,
        default=None,
        help=(
            "hard cap on total LLM requests sent across Pass 1, Pass 2, and retries "
            "(for claude-cli, counts CLI invocations)"
        ),
    )
    p.add_argument(
        "--max-cost",
        type=float,
        default=None,
        help=(
            "estimated USD spend cap across Pass 1 and Pass 2 (estimate only, not a billing "
            "guarantee; refused for unknown model pricing or claude-cli)"
        ),
    )
    p.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="proceed without interactive cost confirmation",
    )
    p.add_argument(
        "--estimate-only",
        action="store_true",
        help="print extraction token/cost estimate and exit without writing or calling an LLM",
    )


def build_subcommand_parser() -> argparse.ArgumentParser:
    p = _SafeArgumentParser(
        prog="penfield-liberate",
        description=(
            "Open-source liberation tool: own your Claude & ChatGPT history in open Markdown "
            "+ typed wikilinks usable by any AI anywhere (zero Penfield account required). "
            "Optional turnkey Penfield bundle & push."
        ),
    )
    p.add_argument("--version", action="version", version=f"penfield-liberate {__version__}")
    sub = p.add_subparsers(dest="command", required=True, parser_class=_SafeArgumentParser)

    # inspect
    sp_ins = sub.add_parser(
        "inspect",
        help="instant offline export summary & LLM cost estimate",
        allow_abbrev=False,
    )
    _add_source_args(sp_ins)
    _add_filter_args(sp_ins)
    sp_ins.add_argument("--json", action="store_true", help="emit machine-readable JSON")

    # export
    sp_exp = sub.add_parser(
        "export",
        help="zero-LLM offline export -> local Markdown vault/",
        allow_abbrev=False,
    )
    _add_source_args(sp_exp)
    _add_filter_args(sp_exp)
    _add_output_target_args(sp_exp)
    _add_penfield_auth_args(sp_exp)
    sp_exp.add_argument(
        "--skill",
        action="store_true",
        help="also emit SKILL.md, AGENTS.md, and staging/batches/ for agent-driven distillation",
    )
    sp_exp.add_argument(
        "--batch-chars",
        type=int,
        default=40_000,
        help="target character budget per staging batch in --skill mode (default 40000)",
    )
    sp_exp.add_argument("--check-format", action="store_true", help="check export format drift")
    sp_exp.add_argument("--dry-run", action="store_true", help="parse + triage only; write nothing")
    sp_exp.add_argument("-v", "--verbose", action="store_true")

    # extract
    sp_ext = sub.add_parser(
        "extract",
        help="LLM distillation with SHA256 cache & Pass-2 linking",
        allow_abbrev=False,
    )
    _add_source_args(sp_ext)
    _add_filter_args(sp_ext)
    _add_output_target_args(sp_ext)
    _add_llm_args(sp_ext)
    _add_penfield_auth_args(sp_ext)
    sp_ext.add_argument("--dry-run", action="store_true", help="plan & triage only; no LLM/writes")
    sp_ext.add_argument("-v", "--verbose", action="store_true")

    # verify
    sp_ver = sub.add_parser(
        "verify",
        help="validate (and optionally repair) a local vault",
        allow_abbrev=False,
    )
    sp_ver.add_argument("vault", help="path to vault directory (or output dir containing vault/)")
    sp_ver.add_argument("--fix", action="store_true", help="auto-repair types, tags, and parity")
    sp_ver.add_argument(
        "--consolidate",
        action="store_true",
        help="rebuild INDEX.md and GRAPH_REPORT.md after verification",
    )
    sp_ver.add_argument("--json", action="store_true", help="emit machine-readable JSON report")

    # consolidate
    sp_con = sub.add_parser(
        "consolidate",
        help="repair vault parity/frontmatter and rebuild INDEX + GRAPH_REPORT",
        allow_abbrev=False,
    )
    sp_con.add_argument("vault", help="path to vault directory (or output dir containing vault/)")
    sp_con.add_argument("--json", action="store_true", help="emit machine-readable JSON report")

    # bundle
    sp_bun = sub.add_parser(
        "bundle",
        help="build penfield-bundle.zip from an existing local vault",
        allow_abbrev=False,
    )
    sp_bun.add_argument("vault", help="path to vault directory (or output dir containing vault/)")
    sp_bun.add_argument(
        "-o",
        "--output",
        default=None,
        help="output ZIP path (default <vault>/../penfield-bundle.zip)",
    )
    sp_bun.add_argument(
        "--include-raw-conversations",
        action="store_true",
        help=(
            "opt in to bundling raw transcripts/artifacts/project docs "
            "(default: distilled memories + native context only)"
        ),
    )

    # push
    sp_push = sub.add_parser(
        "push",
        help="upload any local vault or penfield-bundle.zip to Penfield",
        allow_abbrev=False,
    )
    sp_push.add_argument("target", help="vault directory or penfield-bundle.zip path")
    sp_push.add_argument(
        "--include-raw-conversations",
        action="store_true",
        help=(
            "opt in to pushing raw transcripts/artifacts/project docs "
            "(default: distilled memories + native context only)"
        ),
    )
    sp_push.add_argument(
        "--dry-run",
        action="store_true",
        help="validate bundle and print upload preview without writing to Penfield",
    )
    _add_penfield_auth_args(sp_push, include_flag=False)

    return p


def build_parser() -> argparse.ArgumentParser:
    """Backwards-compatible top-level parser (also keeps existing tests working)."""
    p = _SafeArgumentParser(
        prog="penfield-liberate",
        description=(
            "Open-source liberation tool: own your Claude & ChatGPT history in open Markdown "
            "(zero Penfield required; optional Penfield bundle & push)."
        ),
    )
    _add_source_args(p)
    p.add_argument("--mode", choices=["archive", "extract"], default="archive")
    _add_llm_args(p)
    _add_filter_args(p)
    _add_output_target_args(p)
    p.add_argument("--skill", action="store_true", help="also emit SKILL.md + staging/batches/")
    p.add_argument("--batch-chars", type=int, default=40_000)

    # Penfield import & auth
    _add_penfield_auth_args(p)
    p.add_argument("--login", action="store_true", help="authenticate via OAuth device flow")
    p.add_argument(
        "--reauth",
        action="store_true",
        help="with --login, force fresh OAuth device authorization",
    )
    p.add_argument("--logout", action="store_true", help="clear cached tokens for current origin")
    p.add_argument(
        "--all-origins",
        action="store_true",
        help="with --logout, clear cached tokens for ALL API origins",
    )
    p.add_argument("--auth-status", action="store_true", help="show auth state")

    p.add_argument("--check-format", action="store_true", help="check export format drift")
    p.add_argument("--dry-run", action="store_true", help="parse + triage only; no output/API")
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--version", action="version", version=f"penfield-liberate {__version__}")
    return p


def _resolve_source(args) -> tuple[str, str | None]:
    if getattr(args, "chatgpt", None) and getattr(args, "claude_export", None):
        raise SystemExit("error: cannot specify both --chatgpt and --claude-export")
    if getattr(args, "chatgpt", None):
        return args.chatgpt, "chatgpt"
    if getattr(args, "claude_export", None):
        return args.claude_export, "claude"
    if getattr(args, "path", None):
        return args.path, None
    raise SystemExit("error: provide an export path (positional, --chatgpt, or --claude-export)")


def _resolve_base(args) -> str:
    """Pick the Penfield API base: --api-base wins, then --dev mirror, then env/default."""
    from .ingest import bridge

    if getattr(args, "api_base", None):
        return str(args.api_base)
    if getattr(args, "dev", False):
        return bridge.DEV_API_BASE
    return bridge.API_BASE


def _resolve_vault_dir(raw: str | Path) -> Path:
    from .util import resolve_output_root

    p = resolve_output_root(Path(raw))
    if not p.exists():
        raise SystemExit(f"error: path not found: {p}")
    if not p.is_dir():
        raise SystemExit(f"error: expected a vault directory (not a file): {p}")
    sub_vault = p / "vault"
    if sub_vault.is_symlink():
        raise SystemExit(f"error: refusing symlinked vault directory inside workspace: {sub_vault}")
    if sub_vault.is_dir():
        root_mds = [f.name for f in p.glob("*.md")]
        if not root_mds or all(name in _WORKSPACE_ROOT_DOCS for name in root_mds):
            return sub_vault
    return p


def _resolve_targets(args) -> tuple[bool, bool, bool]:
    """Return ``(want_vault, want_bundle, want_api)``.

    Default is ONE fresh local Markdown vault only (no model calls, no Penfield ZIP).
    Penfield bundle requires ``--bundle``, ``--only penfield``, or ``--to penfield-bundle``.
    Penfield API upload requires explicit ``--penfield`` or ``--to penfield-api``.
    """
    want_vault = True
    want_bundle = bool(getattr(args, "bundle", False))
    want_api = bool(getattr(args, "penfield", False))

    only = getattr(args, "only", None)
    to_raw = getattr(args, "to", None)
    if only and to_raw:
        raise SystemExit("error: cannot specify both --only and --to")
    if only == "obsidian" and (want_api or want_bundle):
        raise SystemExit("error: --only obsidian conflicts with --bundle / --penfield")
    if only == "penfield" and getattr(args, "skill", False):
        raise SystemExit("error: --skill requires a local vault and conflicts with --only penfield")

    if only == "obsidian":
        want_vault, want_bundle = True, False
    elif only == "penfield":
        want_vault, want_bundle = False, True
    elif to_raw:
        tokens = {t.strip().lower() for t in to_raw.split(",") if t.strip()}
        valid = {"obsidian", "vault", "penfield-bundle", "bundle", "penfield-api"}
        bad = tokens - valid
        if bad:
            raise SystemExit(
                f"error: unknown --to target(s): {sorted(bad)} "
                "(use obsidian, penfield-bundle, or penfield-api)"
            )
        want_vault = bool(tokens & {"obsidian", "vault"})
        want_bundle = want_bundle or bool(tokens & {"penfield-bundle", "bundle"})
        want_api = want_api or ("penfield-api" in tokens)

    if getattr(args, "skill", False):
        want_vault = True
    return want_vault, want_bundle, want_api


def _check_format_cmd(path: Path, source: str | None) -> int:
    from .archive import materialize_export
    from .fingerprint import check_format

    try:
        with materialize_export(path) as local_path:
            report = check_format(local_path, source)
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc

    added, removed = report["added"], report["removed"]
    print(f"Format check ({report['source']}):")
    if not added:
        print("  No drift: no new content types, block types, files, or mechanisms.")
    for a in added:
        print("  + NEW vs baseline (possible undocumented change): " + a)
    if removed:
        print(
            f"  (informational: this export lacks {len(removed)} known feature(s) the "
            "baseline has — normal for a single export)"
        )
    pa = report.get("path_added", [])
    if pa:
        print(f"  (informational: {len(pa)} new structural path(s) vs baseline)")
    return 2 if added else 0


def _hash_file_contents(h: Any, file_path: Path) -> None:
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)


def _compute_input_fingerprint(
    path: Path,
    source: str | None,
    args: Any,
    *,
    extract_mode: bool,
) -> str:
    """Compute a deterministic fingerprint of the source input + job options for safe resume."""
    h = hashlib.sha256()
    resolved = path.resolve()
    h.update(
        f"source={source or 'auto'}|extract={extract_mode}|"
        f"skill={bool(getattr(args, 'skill', False))}\n".encode()
    )
    for fld in (
        "min_signal",
        "min_messages",
        "top",
        "since",
        "include_shared",
        "include_thinking",
        "include_group_chats",
        "include_branches",
        "allow_remote_images",
        "skip_native_memory",
        "skip_projects",
        "tag_prefix",
        "batch_chars",
        "init_obsidian",
        "bundle",
        "only",
        "to",
        "include_raw_conversations",
        "penfield",
        "dev",
        "api_base",
        "llm_provider",
        "llm_model",
        "extract_model",
        "no_pass2",
    ):
        h.update(f"{fld}={getattr(args, fld, None)!r}\n".encode())
    h.update(f"resolved_api_base={_resolve_base(args)!r}\n".encode())
    if resolved.is_file():
        st = resolved.stat()
        h.update(f"file:{resolved.name}:{st.st_size}:".encode())
        _hash_file_contents(h, resolved)
    elif resolved.is_dir():
        for child in sorted(resolved.rglob("*")):
            if child.is_file() and not child.is_symlink():
                st = child.stat()
                rel = child.relative_to(resolved).as_posix()
                h.update(f"entry:{rel}:{st.st_size}:".encode())
                _hash_file_contents(h, child)
                h.update(b"\n")
    return h.hexdigest()[:32]


def _acquire_output_job(
    out_dir: Path,
    fingerprint: str,
    *,
    mode: str,
) -> tuple[bool, Path, dict[str, Any]]:
    """Allow a fresh destination OR resuming the exact same interrupted job.

    Refuses occupied destinations or changed inputs without modifying any user file.
    """
    from .util import atomic_write_text, ensure_private_dir, reject_symlink_path

    reject_symlink_path(out_dir, check_all_ancestors=True)
    meta_dir = out_dir / "meta"
    job_path = meta_dir / "job.json"
    if out_dir.exists():
        if not out_dir.is_dir():
            raise SystemExit(f"error: output path exists and is not a directory: {out_dir}")
        if any(out_dir.iterdir()):
            if job_path.is_file() and not job_path.is_symlink():
                try:
                    existing_job = json.loads(job_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    raise SystemExit(
                        f"error: refusing occupied destination {out_dir}: unreadable "
                        f"meta/job.json ({exc}). Choose a fresh -o/--output-dir."
                    ) from exc
                if (
                    isinstance(existing_job, dict)
                    and existing_job.get("status") == "in_progress"
                    and existing_job.get("input_fingerprint") == fingerprint
                    and existing_job.get("mode") == mode
                ):
                    return True, job_path, existing_job
                if isinstance(existing_job, dict) and existing_job.get("status") in (
                    "completed",
                    "completed_partial",
                ):
                    raise SystemExit(
                        f"error: destination {out_dir} already contains a completed export. "
                        "Repeat imports and historical merges are not supported; choose a fresh "
                        "-o/--output-dir."
                    )
                raise SystemExit(
                    f"error: destination {out_dir} contains an interrupted job for different "
                    "inputs or options. Refusing to modify existing files; choose a fresh "
                    "-o/--output-dir."
                )
            raise SystemExit(
                f"error: refusing occupied destination {out_dir} without modifying existing "
                "user files. Choose a fresh -o/--output-dir."
            )

    ensure_private_dir(out_dir)
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "status": "in_progress",
        "mode": mode,
        "input_fingerprint": fingerprint,
        "started_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    atomic_write_text(job_path, json.dumps(payload, indent=2) + "\n")
    return False, job_path, payload


def _complete_output_job(
    job_path: Path,
    payload: dict[str, Any],
    *,
    partial_info: dict[str, Any] | None = None,
) -> None:
    from .util import atomic_write_text

    done = dict(payload)
    if partial_info:
        done["status"] = "completed_partial"
        done["damaged_files"] = list(partial_info.get("damaged_files") or [])
        done["saved_conversations"] = int(partial_info.get("saved_conversations") or 0)
        done["failed_shards"] = int(partial_info.get("failed_shards") or 0)
        done["extraction_errors"] = int(partial_info.get("extraction_errors") or 0)
    else:
        done["status"] = "completed"
    done["completed_at"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    atomic_write_text(job_path, json.dumps(done, indent=2) + "\n")


def _reconcile_harvested_context_dnr(conversations: list[Any]) -> list[Any]:
    """Re-select harvested ChatGPT context after DNR exclusions; drop temporary candidate lists."""
    dnr_conv_ids: set[str] = set()
    for c in conversations:
        if c.kind == "conversation" and c.do_not_remember:
            dnr_conv_ids.add(c.id)
            sid = c.metadata.get("stable_id") if isinstance(c.metadata, dict) else None
            if isinstance(sid, str) and sid.strip():
                dnr_conv_ids.add(sid.strip())

    out: list[Any] = []
    for c in conversations:
        if (
            c.kind in ("native_memory", "custom_instructions")
            and isinstance(c.metadata, dict)
            and c.metadata.get("harvested_from_conversations")
        ):
            candidates = c.metadata.pop("harvested_candidates", None)
            if dnr_conv_ids:
                if isinstance(candidates, list):
                    eligible = [
                        cand
                        for cand in candidates
                        if isinstance(cand, dict)
                        and str(cand.get("conversation_id") or "") not in dnr_conv_ids
                        and str(cand.get("text") or "").strip()
                    ]
                    if not eligible:
                        continue
                    best = eligible[0]
                    if c.messages:
                        c.messages[0].content = str(best["text"])
                    c.metadata["source_conversation_id"] = str(best.get("conversation_id") or "")
                else:
                    src_cid = str(c.metadata.get("source_conversation_id") or "")
                    if src_cid and src_cid in dnr_conv_ids:
                        continue
        out.append(c)
    return out


def _format_empty_triage_hint(
    total_convs: int,
    *,
    min_signal: float | None,
    min_messages: int | None,
    since: str | None = None,
    top: int | None = None,
) -> str:
    """Return an actionable hint when triage filters out all parsed conversations."""
    filters: list[str] = []
    if min_signal is not None:
        filters.append(f"--min-signal {min_signal}")
    if min_messages is not None:
        filters.append(f"--min-messages {min_messages}")
    if since:
        filters.append(f"--since {since}")
    if top is not None:
        filters.append(f"--top {top}")
    filter_clause = f" ({', '.join(filters)})" if filters else ""
    return (
        f"All {total_convs} conversation(s) were filtered out by triage{filter_clause}. "
        "Lower --min-signal (default 0.0) or --min-messages (default 2) to keep more."
    )


def _parse_and_triage(path: Path, source: str | None, args):
    from .archive import Archive, catalog_archive_media, materialize_export
    from .drift import collect_drift
    from .extractors.triage import triage
    from .inspect_cmd import default_note_importance, filter_conversations, select_top_kept
    from .parsers.base import apply_conflicting_dnr_exclusions
    from .parsers.registry import detect_and_parse_with_meta

    print(f"Parsing {path} ...", file=sys.stderr)
    excluded_media_refs: set[str] = set()
    duplicates_dropped = 0
    try:
        with materialize_export(path) as local_path:
            include_shared_opt = bool(getattr(args, "include_shared", False))
            include_branches_opt = bool(getattr(args, "include_branches", False))
            conversations, detected_source, duplicates_dropped = detect_and_parse_with_meta(
                local_path,
                source,
                include_thinking=bool(getattr(args, "include_thinking", False)),
                include_shared=include_shared_opt,
                include_branches=include_branches_opt,
            )
            apply_conflicting_dnr_exclusions(conversations)
            drift_summary = collect_drift(
                conversations, export_path=local_path, source=detected_source
            )
            excl_media_refs_in: set[str] = set()
            excl_conv_ids: set[str] = set()
            for c_excl in conversations:
                is_excl_shared = (not include_shared_opt) and bool(c_excl.metadata.get("shared"))
                if not (c_excl.do_not_remember or is_excl_shared):
                    continue
                if c_excl.id:
                    excl_conv_ids.add(c_excl.id)
                for att in c_excl.attachments:
                    if att.original_path:
                        excl_media_refs_in.add(att.original_path)
                    if att.filename:
                        excl_media_refs_in.add(att.filename)
            archive_media = []
            try:
                with Archive(local_path) as ar:
                    archive_media = catalog_archive_media(
                        ar,
                        exclude_media_refs=excl_media_refs_in,
                        exclude_conv_ids=excl_conv_ids,
                        excluded_refs_out=excluded_media_refs,
                    )
            except Exception:  # noqa: BLE001 - multimedia cataloging is always best-effort
                archive_media = []
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc

    # Assign deterministic stable IDs (id, id#2, ...) BEFORE `--since`/`--skip-*` filtering.
    raw_conversations = conversations
    raw_sources: set[str] = {c.source for c in raw_conversations if c.source}
    if detected_source:
        raw_sources.add(detected_source)
    if source:
        raw_sources.add(source)
    seen_raw_ids: set[str] = set()
    for c_raw in raw_conversations:
        base_id = c_raw.id
        sid = base_id
        if sid in seen_raw_ids:
            n = 2
            while f"{base_id}#{n}" in seen_raw_ids:
                n += 1
            sid = f"{base_id}#{n}"
        seen_raw_ids.add(sid)
        c_raw.metadata["stable_id"] = sid

    raw_conversations = _reconcile_harvested_context_dnr(raw_conversations)

    if not raw_conversations and duplicates_dropped == 0:
        raise SystemExit(
            f"error: recognized {detected_source} export at {path} contained 0 conversations "
            "or context items; nothing to export."
        )

    excluded_shared = (
        0
        if bool(getattr(args, "include_shared", False))
        else sum(1 for c in raw_conversations if c.metadata.get("shared"))
    )
    failed_records = sum(
        1 for c in raw_conversations if c.id.startswith(("parse-error::", "record-parse-error::"))
    )
    ambiguous_records = sum(
        1
        for c in raw_conversations
        if isinstance(c.metadata, dict) and c.metadata.get("ambiguous_dnr")
    )
    conversations = filter_conversations(
        raw_conversations,
        skip_native_memory=bool(getattr(args, "skip_native_memory", False)),
        skip_projects=bool(getattr(args, "skip_projects", False)),
        include_shared=bool(getattr(args, "include_shared", False)),
        since=getattr(args, "since", None),
    )

    excluded_dnr = sum(1 for c in raw_conversations if c.do_not_remember)

    arch_min_sig = -1e9 if args.min_signal is None else args.min_signal
    arch_min_msg = 0 if args.min_messages is None else args.min_messages
    archive_results = triage(
        conversations,
        min_signal=arch_min_sig,
        min_messages=arch_min_msg,
    )
    arch_kept_raw = select_top_kept(
        [(r.conversation, r.score) for r in archive_results if r.keep],
        getattr(args, "top", None),
    )
    vault_kept = [(c, default_note_importance(s)) for c, s in arch_kept_raw]

    include_group_chats = bool(getattr(args, "include_group_chats", False))
    distill_pool = [
        c
        for c in conversations
        if include_group_chats or not (c.is_group_chat or c.metadata.get("group_chat"))
    ]
    distill_min_sig = 0.0 if args.min_signal is None else args.min_signal
    distill_min_msg = 2 if args.min_messages is None else args.min_messages
    distill_results = triage(
        distill_pool,
        min_signal=distill_min_sig,
        min_messages=distill_min_msg,
    )
    distill_kept_raw = select_top_kept(
        [(r.conversation, r.score) for r in distill_results if r.keep],
        getattr(args, "top", None),
    )
    distill_kept = [(c, default_note_importance(s)) for c, s in distill_kept_raw]

    # Disjoint total reconciliation: input = written + excluded (+ duplicates) + failed
    written_obj_ids = {id(c) for c, _ in vault_kept}
    n_input_all = len(raw_conversations) + duplicates_dropped
    n_failed_all = 0
    n_written_all = 0
    n_excl_dnr = 0
    n_excl_shared = 0
    n_excl_filtered = 0
    include_shared_flag = bool(getattr(args, "include_shared", False))
    for c_rec in raw_conversations:
        if c_rec.id.startswith(("parse-error::", "record-parse-error::")):
            n_failed_all += 1
        elif id(c_rec) in written_obj_ids:
            n_written_all += 1
        elif c_rec.do_not_remember:
            n_excl_dnr += 1
        elif (not include_shared_flag) and c_rec.metadata.get("shared"):
            n_excl_shared += 1
        else:
            n_excl_filtered += 1
    n_excluded_all = n_excl_dnr + n_excl_shared + n_excl_filtered

    n_total = sum(1 for c in raw_conversations if c.kind == "conversation")
    n_arch_conv = sum(
        1
        for c, _ in vault_kept
        if c.kind == "conversation"
        and not c.id.startswith(("parse-error::", "record-parse-error::"))
    )
    n_distill_conv = sum(1 for c, _ in distill_kept if c.kind == "conversation")
    n_tier0 = sum(1 for c, _ in vault_kept if c.kind != "conversation")
    ambig_note = f", ambiguous {ambiguous_records}" if ambiguous_records else ""
    dup_note = f", {duplicates_dropped} duplicate(s) dropped" if duplicates_dropped else ""
    print(
        f"Parsed {n_input_all} items ({n_total} conversations{dup_note}). "
        f"Archived {n_arch_conv}/{n_total} conversations + {n_tier0} native context items "
        f"(excluded {excluded_dnr} DNR, {excluded_shared} shared{ambig_note}, "
        f"failed {failed_records}; selected {n_distill_conv} for distillation).",
        file=sys.stderr,
    )
    dup_totals = f" + duplicates {duplicates_dropped}" if duplicates_dropped else ""
    print(
        f"Totals: input {n_input_all} = written {n_written_all} + "
        f"excluded {n_excluded_all} (DNR {n_excl_dnr}, shared {n_excl_shared}, "
        f"filtered {n_excl_filtered}){dup_totals} + failed {n_failed_all}.",
        file=sys.stderr,
    )
    n_eligible_arch = sum(
        1
        for c in raw_conversations
        if c.kind == "conversation"
        and not c.do_not_remember
        and not c.id.startswith(("parse-error::", "record-parse-error::"))
        and (include_shared_flag or not c.metadata.get("shared"))
    )
    n_eligible_distill = sum(
        1
        for c in raw_conversations
        if c.kind == "conversation"
        and not c.do_not_remember
        and not c.id.startswith(("parse-error::", "record-parse-error::"))
        and (include_shared_flag or not c.metadata.get("shared"))
        and (include_group_chats or not (c.is_group_chat or c.metadata.get("group_chat")))
    )
    is_distill_run = bool(
        getattr(args, "extract", False)
        or getattr(args, "cmd", None) == "extract"
        or getattr(args, "skill", False)
    )
    if n_arch_conv == 0 and n_eligible_arch > 0:
        print(
            _format_empty_triage_hint(
                n_eligible_arch,
                min_signal=distill_min_sig if is_distill_run else args.min_signal,
                min_messages=distill_min_msg if is_distill_run else args.min_messages,
                since=getattr(args, "since", None),
                top=getattr(args, "top", None),
            ),
            file=sys.stderr,
        )
    elif is_distill_run and n_distill_conv == 0 and n_eligible_distill > 0:
        print(
            _format_empty_triage_hint(
                n_eligible_distill,
                min_signal=distill_min_sig,
                min_messages=distill_min_msg,
                since=getattr(args, "since", None),
                top=getattr(args, "top", None),
            ),
            file=sys.stderr,
        )
    om_branch_convs = [
        c
        for c, _ in vault_kept
        if c.kind == "conversation" and (c.omitted_branch_endpoints or c.omitted_branch_messages)
    ]
    if om_branch_convs:
        om_ep_tot = sum(c.omitted_branch_endpoints for c in om_branch_convs)
        om_msg_tot = sum(c.omitted_branch_messages for c in om_branch_convs)
        if bool(getattr(args, "include_branches", False)):
            print(
                f"Alternate branches included: {om_ep_tot} branch endpoint(s) "
                f"({om_msg_tot} message(s)) across {len(om_branch_convs)} conversation(s).",
                file=sys.stderr,
            )
        else:
            print(
                f"Omitted alternate branches: {om_ep_tot} branch endpoint(s) "
                f"({om_msg_tot} message(s)) across {len(om_branch_convs)} conversation(s) "
                "(pass --include-branches to append them inside a verified marker).",
                file=sys.stderr,
            )
    if drift_summary.canvas_updates_skipped:
        incomplete_artifacts = sum(1 for c in conversations for a in c.artifacts if a.incomplete)
        unresolved = drift_summary.warning_counts.get("canvas_update_unresolved_target", 0)
        if incomplete_artifacts > 0 and unresolved > 0:
            detail = (
                f"{incomplete_artifacts} artifact note(s) marked incomplete; "
                f"{unresolved} update(s) targeted an unknown/unmatched document."
            )
        elif incomplete_artifacts > 0:
            detail = f"{incomplete_artifacts} affected artifact note(s) marked incomplete."
        elif unresolved > 0:
            detail = (
                f"{unresolved} update(s) targeted an unknown/unmatched document; "
                "no existing artifact note was marked incomplete."
            )
        else:
            detail = "no existing artifact note was marked incomplete."
        print(
            f"Warning: {drift_summary.canvas_updates_skipped} Canvas update(s) were skipped or "
            f"truncated during replay; {detail}",
            file=sys.stderr,
        )
    if ambiguous_records:
        print(
            f"Warning: skipped {ambiguous_records} record(s) with ambiguous or conflicting "
            "do_not_remember exclusion flags (fail-closed).",
            file=sys.stderr,
        )
    return (
        conversations,
        archive_results,
        vault_kept,
        distill_results,
        distill_kept,
        drift_summary,
        archive_media,
        excluded_media_refs,
        raw_sources,
    )


def _is_vault_input(path: Path) -> bool:
    """Return True if *path* looks like an existing Markdown vault rather than a raw export."""
    if not path.is_dir():
        return False
    if (path / "conversations.json").exists() or any(path.glob("conversations-*.json")):
        return False
    from .archive import _dir_has_zip_files

    if _dir_has_zip_files(path):
        return False
    if (path / "vault").is_dir() and any((path / "vault").rglob("*.md")):
        return True
    return any(path.rglob("*.md"))


def _confirm_llm_spend(convs, provider, args) -> bool:
    """Print estimate and require explicit confirmation unless ``--yes`` or loopback ``ollama``."""
    from .extractors.budget import PRICING_AS_OF, lookup_model_pricing
    from .inspect_cmd import estimate_llm_costs

    include_p2 = not bool(getattr(args, "no_pass2", False))
    est = estimate_llm_costs(convs, include_pass2=include_p2)
    is_local_ollama = (
        provider.name == "ollama" and getattr(provider, "is_local_loopback", lambda: True)()
    )
    if is_local_ollama:
        cost_str = " | est. cost: free (local)"
    elif provider.name == "ollama":
        host = getattr(provider, "target_host", lambda: "remote")()
        cost_str = f" | remote Ollama host: {host} (not local)"
    elif provider.name == "claude-cli":
        cost_str = " | claude-cli invocations (use --max-calls to cap)"
    else:
        rates = lookup_model_pricing(provider.name, provider.model, is_local_loopback=False)
        if rates is not None:
            in_r, out_r = rates
            lo = (est["estimated_input_tokens_low"] / 1_000_000.0) * in_r + (
                est["estimated_output_tokens_low"] / 1_000_000.0
            ) * out_r
            hi = (est["estimated_input_tokens_high"] / 1_000_000.0) * in_r + (
                est["estimated_output_tokens_high"] / 1_000_000.0
            ) * out_r
            lo_s = "<$0.01" if lo < 0.01 else f"${lo:.2f}"
            hi_s = "<$0.01" if hi < 0.01 else f"${hi:.2f}"
            rng = lo_s if lo_s == hi_s else f"{lo_s}–{hi_s}"
            cost_str = (
                f" | est. cost: {rng} (prices as of {PRICING_AS_OF}; "
                "estimate only, not a billing guarantee)"
            )
        else:
            cost_str = f" | est. cost: unavailable for {provider.model}"
    p1_c = est.get("estimated_pass1_calls", len(convs))
    p2_c = est.get("estimated_pass2_calls", 0)
    print(
        f"Extract plan: {len(convs)} conversations (~{p1_c} Pass-1 + ~{p2_c} Pass-2 calls) "
        f"via {args.llm_provider}/{provider.model} "
        f"(~{est['estimated_input_tokens']:,} in / "
        f"~{est['estimated_output_tokens']:,} out tokens{cost_str}).",
        file=sys.stderr,
    )
    if getattr(args, "estimate_only", False) or getattr(args, "dry_run", False):
        return False
    if getattr(args, "yes", False) or is_local_ollama:
        return True
    if not sys.stdin.isatty():
        target_desc = (
            f"remote Ollama ({getattr(provider, 'target_host', lambda: 'remote')()})"
            if provider.name == "ollama"
            else "paid LLM extraction"
        )
        raise SystemExit(
            f"error: {target_desc} requires explicit confirmation in non-interactive mode. "
            "Re-run with --yes (or use --estimate-only / local loopback ollama)."
        )
    try:
        prompt_msg = (
            f"Send {len(convs)} conversations to remote Ollama host "
            f"{getattr(provider, 'target_host', lambda: 'remote')()}? [y/N] "
            if provider.name == "ollama"
            else "Proceed with LLM extraction? [y/N] "
        )
        answer = input(prompt_msg).strip().lower()
    except EOFError:
        return False
    return answer in ("y", "yes")


def _run_extract_pipeline(
    convs,
    args,
    vault_dir: Path,
    meta_dir: Path,
    *,
    provider=None,
    preserve_existing_reports: bool = False,
    written_paths_out: set[str] | None = None,
    content_overrides_out: dict[str, Any] | None = None,
) -> tuple[object | None, int, bool]:
    """Run Pass-1 + Pass-2 extraction. Returns ``(consolidated, error_count, budget_hit)``."""
    from .extractors.cache import ExtractCache
    from .extractors.consolidate import consolidate
    from .extractors.extract import (
        extract_conversations,
        link_cross_conversation,
        load_prompt,
    )
    from .extractors.llm import get_provider
    from .output.vault import write_extracted

    prov = provider or get_provider(args.llm_provider, args.extract_model or args.llm_model)
    cache = None if getattr(args, "no_cache", False) else ExtractCache(meta_dir / ".extract-cache")
    prompt = load_prompt()
    done, lock = [0], threading.Lock()

    def progress() -> None:
        with lock:
            done[0] += 1
            sys.stderr.write(f"\r  extracted {done[0]}/{len(convs)}")
            sys.stderr.flush()

    results = extract_conversations(
        convs,
        prov,
        prompt,
        concurrency=args.concurrency,
        on_done=progress,
        cache=cache,
    )
    if convs:
        sys.stderr.write("\n")

    cached_hits = sum(1 for r in results if r.from_cache)
    p1_budget_hits = sum(1 for r in results if r.budget_exceeded)
    err_count = sum(1 for r in results if r.error)
    cons_p1 = consolidate(results)

    pass2_rels = []
    pass2_errors: list[str] = []
    pass2_budget_hits: list[str] = []
    if p1_budget_hits == 0 and not getattr(args, "no_pass2", False) and len(cons_p1.items) >= 2:
        print("Pass 2: cross-conversation graph linking ...", file=sys.stderr)
        pass2_rels = link_cross_conversation(
            cons_p1.items,
            cons_p1.entities,
            prov,
            cache=cache,
            concurrency=args.concurrency,
            errors_out=pass2_errors,
            budget_hit_out=pass2_budget_hits,
        )
    err_count += len(pass2_errors)
    budget_hit = p1_budget_hits > 0 or len(pass2_budget_hits) > 0

    cons = consolidate(results, extra_relationships=pass2_rels)
    n = write_extracted(
        cons.items,
        cons.entities,
        cons.merge_candidates,
        vault_dir,
        tag_prefix=args.tag_prefix,
        relationships=cons.relationships,
        meta_dir=meta_dir,
        write_reports=True,
        preserve_existing_reports=preserve_existing_reports,
        written_paths_out=written_paths_out,
        content_overrides_out=content_overrides_out,
    )
    print(
        f"Extract: {len(cons.items)} memories, {len(cons.entities)} entities, "
        f"{len(cons.relationships)} relationships ({len(pass2_rels)} cross-chat), "
        f"{cached_hits}/{len(convs)} from cache, {err_count} error(s) -> {vault_dir} ({n} files).",
        file=sys.stderr,
    )
    filtered_total = sum(r.filtered_items_count for r in results if not r.error)
    all_filtered_convs = [
        r for r in results if not r.error and not r.items and r.filtered_items_count > 0
    ]
    if len(cons.items) == 0 and filtered_total > 0:
        print(
            f"Warning: LLM returned {filtered_total} candidate item(s) across "
            f"{len(all_filtered_convs)} conversation(s), but all {filtered_total} were filtered "
            "out by minimum length/word/score quality thresholds (0 kept).",
            file=sys.stderr,
        )
    elif all_filtered_convs:
        conv_filtered_total = sum(r.filtered_items_count for r in all_filtered_convs)
        print(
            f"Warning: {len(all_filtered_convs)} conversation(s) had all "
            f"{conv_filtered_total} returned candidate item(s) filtered out (0 kept for "
            "those conversation(s)).",
            file=sys.stderr,
        )
    if err_count > 0:
        from .util import sanitize_error_text

        non_budget_errs: dict[str, int] = {}
        for r in results:
            if r.error and not r.budget_exceeded:
                safe_msg = sanitize_error_text(str(r.error)).strip()
                if safe_msg:
                    non_budget_errs[safe_msg] = non_budget_errs.get(safe_msg, 0) + 1
        for p2_err in pass2_errors:
            safe_msg = sanitize_error_text(str(p2_err)).strip()
            if safe_msg:
                non_budget_errs[safe_msg] = non_budget_errs.get(safe_msg, 0) + 1
        if non_budget_errs:
            verbose_flag = bool(getattr(args, "verbose", False))
            err_items = list(non_budget_errs.items())
            shown = err_items if verbose_flag else err_items[:5]
            print("Extraction errors:", file=sys.stderr)
            for emsg, cnt in shown:
                suffix = f" (x{cnt})" if cnt > 1 else ""
                print(f"  - {emsg}{suffix}", file=sys.stderr)
            hidden = len(err_items) - len(shown)
            if hidden > 0:
                print(
                    f"  ... and {hidden} more distinct error(s) (re-run with -v to see all).",
                    file=sys.stderr,
                )
    if budget_hit:
        tracker = getattr(prov, "budget", None)
        snap = tracker.snapshot() if tracker is not None else {}
        calls_used = snap.get("calls_made", 0)
        est_usd = snap.get("estimated_cost_usd", 0.0)
        rem_parts: list[str] = []
        if p1_budget_hits:
            rem_parts.append(f"{p1_budget_hits} conversation(s) remaining in Pass 1")
        if pass2_budget_hits:
            rem_parts.append(f"{len(pass2_budget_hits)} group(s) remaining in Pass 2")
        rem_msg = ", ".join(rem_parts) or "remaining work paused"
        print(
            f"Budget cap reached ({calls_used} request(s) sent, ~${est_usd:.4f} est. USD; "
            f"{rem_msg}). Completed results are saved in {meta_dir / '.extract-cache'}; "
            "raise --max-calls / --max-cost and re-run the same command to resume without "
            "repeating paid calls.",
            file=sys.stderr,
        )
    return cons, err_count, budget_hit


def _cmd_inspect(args) -> int:
    from .archive import DOWNLOAD_MANIFEST_GUIDANCE, is_download_manifest, materialize_export
    from .inspect_cmd import format_inspect_report, inspect_export

    raw_path, source = _resolve_source(args)
    path = Path(raw_path).expanduser()
    if not path.exists():
        raise SystemExit(f"error: path not found: {path}")
    if is_download_manifest(path):
        raise SystemExit(f"error: {DOWNLOAD_MANIFEST_GUIDANCE}")
    try:
        with materialize_export(path) as local_path:
            summary = inspect_export(
                local_path,
                source,
                min_signal=args.min_signal,
                min_messages=args.min_messages,
                include_shared=args.include_shared,
                include_thinking=bool(getattr(args, "include_thinking", False)),
                include_group_chats=bool(getattr(args, "include_group_chats", False)),
                include_branches=bool(getattr(args, "include_branches", False)),
                skip_native_memory=args.skip_native_memory,
                skip_projects=args.skip_projects,
                since=args.since,
                top=args.top,
            )
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(format_inspect_report(summary))
        if summary.get("distill_conversations", 0) == 0:
            non_excluded = max(
                0,
                int(summary.get("parsed_items", 0))
                - int(summary.get("excluded_dnr", 0))
                - int(summary.get("excluded_shared", 0)),
            )
            skipped_by_triage = int(summary.get("skipped_by_triage", 0))
            filtered_out = skipped_by_triage or (
                non_excluded if summary.get("archived_conversations", 0) == 0 else 0
            )
            if filtered_out > 0:
                print(
                    _format_empty_triage_hint(
                        filtered_out,
                        min_signal=0.0 if args.min_signal is None else args.min_signal,
                        min_messages=2 if args.min_messages is None else args.min_messages,
                        since=args.since,
                        top=args.top,
                    ),
                    file=sys.stderr,
                )
    return 0


def _cmd_export(args, *, extract_mode: bool = False) -> int:
    raw_path, source = _resolve_source(args)
    path = Path(raw_path).expanduser()
    if not path.exists():
        raise SystemExit(f"error: path not found: {path}")

    if getattr(args, "estimate_only", False) and getattr(args, "check_format", False):
        raise SystemExit("error: --estimate-only cannot be combined with --check-format.")

    # Refuse download-link manifests immediately with clear browser-download guidance.
    from .archive import DOWNLOAD_MANIFEST_GUIDANCE, is_download_manifest

    if is_download_manifest(path):
        raise SystemExit(f"error: {DOWNLOAD_MANIFEST_GUIDANCE}")

    if getattr(args, "check_format", False):
        return _check_format_cmd(path, source)

    from .util import resolve_output_root

    want_vault, want_bundle, want_api = _resolve_targets(args)
    explicit_out = getattr(args, "output_dir", None) is not None
    out_dir = resolve_output_root(Path(getattr(args, "output_dir", None) or "./liberated"))
    meta_dir = out_dir / "meta"

    # Existing-vault `extract <vault>` uses the exact same pre-flight pipeline (filters,
    # dry-run, estimate-only, confirmation) before any LLM call or write!
    if extract_mode and source is None and _is_vault_input(path):
        if not want_vault:
            raise SystemExit(
                "error: --only penfield / non-vault --to targets cannot be used when extracting "
                "from an existing vault; extract writes distilled notes into the vault. Omit "
                "--only/--to or run `bundle`/`push`."
            )
        from .extractors.extract import conversations_from_vault
        from .extractors.llm import get_provider
        from .extractors.triage import triage
        from .inspect_cmd import filter_conversations, select_top_kept
        from .output.bundle import build_bundle

        vault_dir = _resolve_vault_dir(path)
        is_dry_or_est_v = bool(getattr(args, "estimate_only", False)) or bool(
            getattr(args, "dry_run", False)
        )
        out_res = out_dir.resolve()
        is_separate_out = explicit_out and (
            out_res != vault_dir.resolve() and out_res != vault_dir.parent.resolve()
        )
        target_vault = (out_dir / "vault") if is_separate_out else vault_dir
        vault_job_fp = (
            _compute_input_fingerprint(vault_dir, "vault", args, extract_mode=True)
            if is_separate_out
            else ""
        )
        if is_separate_out and not is_dry_or_est_v:
            from .util import reject_symlink_path

            reject_symlink_path(out_dir, check_all_ancestors=True)
            if out_dir.exists():
                if not out_dir.is_dir():
                    raise SystemExit(f"error: output path exists and is not a directory: {out_dir}")
                if any(out_dir.iterdir()):
                    job_file_v = meta_dir / "job.json"
                    ok_resume_v = False
                    if job_file_v.is_file() and not job_file_v.is_symlink():
                        try:
                            ej_v = json.loads(job_file_v.read_text(encoding="utf-8"))
                            ok_resume_v = (
                                isinstance(ej_v, dict)
                                and ej_v.get("status") == "in_progress"
                                and ej_v.get("input_fingerprint") == vault_job_fp
                                and ej_v.get("mode") == "extract_vault"
                            )
                        except (OSError, json.JSONDecodeError):
                            ok_resume_v = False
                    if not ok_resume_v:
                        raise SystemExit(
                            f"error: refusing occupied destination {out_dir} without modifying "
                            "existing user files. Choose a fresh -o/--output-dir (or resume the "
                            "exact same interrupted job, or omit -o to update the existing vault "
                            "in place)."
                        )
        local_meta = (
            meta_dir
            if explicit_out
            else (vault_dir.parent / "meta" if vault_dir.name == "vault" else meta_dir)
        )
        raw_convs = conversations_from_vault(
            vault_dir,
            include_group_chats=bool(getattr(args, "include_group_chats", False)),
        )
        filtered = filter_conversations(
            raw_convs,
            skip_native_memory=bool(getattr(args, "skip_native_memory", False)),
            skip_projects=bool(getattr(args, "skip_projects", False)),
            include_shared=bool(getattr(args, "include_shared", False)),
            since=getattr(args, "since", None),
        )
        eff_min_sig = 0.0 if args.min_signal is None else args.min_signal
        eff_min_msg = 2 if args.min_messages is None else args.min_messages
        t_res = triage(
            filtered,
            min_signal=eff_min_sig,
            min_messages=eff_min_msg,
        )
        kept_raw = select_top_kept(
            [(r.conversation, r.score) for r in t_res if r.keep],
            getattr(args, "top", None),
        )
        convs = [c for c, _ in kept_raw]
        provider = get_provider(args.llm_provider, args.extract_model or args.llm_model)
        from .extractors.budget import validate_budget_args

        provider.budget = validate_budget_args(
            provider,
            max_calls=getattr(args, "max_calls", None),
            max_cost=getattr(args, "max_cost", None),
        )
        if getattr(args, "estimate_only", False) or getattr(args, "dry_run", False):
            if not convs and raw_convs:
                print(
                    _format_empty_triage_hint(
                        len(raw_convs),
                        min_signal=eff_min_sig,
                        min_messages=eff_min_msg,
                        since=getattr(args, "since", None),
                        top=getattr(args, "top", None),
                    ),
                    file=sys.stderr,
                )
            _confirm_llm_spend(convs, provider, args)
            if getattr(args, "dry_run", False):
                print("Dry run complete (no LLM calls or writes performed).", file=sys.stderr)
            return 0
        if not convs:
            print(
                "0 conversations matched triage/filters in vault; skipping LLM extraction.",
                file=sys.stderr,
            )
            if raw_convs:
                print(
                    _format_empty_triage_hint(
                        len(raw_convs),
                        min_signal=eff_min_sig,
                        min_messages=eff_min_msg,
                        since=getattr(args, "since", None),
                        top=getattr(args, "top", None),
                    ),
                    file=sys.stderr,
                )
            return 0
        if not _confirm_llm_spend(convs, provider, args):
            return 0
        try:
            provider.validate_credentials()
        except RuntimeError as exc:
            raise SystemExit(f"error: {exc}") from exc

        is_resume_v = False
        job_path_v: Path | None = None
        job_payload_v: dict[str, Any] | None = None
        if is_separate_out:
            is_resume_v, job_path_v, job_payload_v = _acquire_output_job(
                out_dir, vault_job_fp, mode="extract_vault"
            )
            if is_resume_v:
                print(f"Resuming interrupted extract_vault job in {out_dir} ...", file=sys.stderr)

        include_raw = bool(getattr(args, "include_raw_conversations", False))
        from .schema import TIER0_GOLD_NOTE_TYPES
        from .util import ensure_private_dir, reject_symlink_path
        from .vault_io import read_vault, write_text_if_changed

        source_notes = read_vault(vault_dir)
        tier0_gold_notes = [
            n for n in source_notes if n.is_penfield_gold and n.note_type in TIER0_GOLD_NOTE_TYPES
        ]
        tier0_gold_paths = {n.rel_path for n in tier0_gold_notes}

        selected_raw_paths: set[str] = set()
        if include_raw:
            for c_sel in convs:
                svp = (
                    c_sel.metadata.get("source_vault_path")
                    if isinstance(c_sel.metadata, dict)
                    else None
                )
                if isinstance(svp, str) and svp.strip():
                    selected_raw_paths.add(svp.strip())

        if is_separate_out:
            ensure_private_dir(target_vault)
            target_root_res = target_vault.resolve()
            source_by_rel = {n.rel_path: n for n in source_notes}
            paths_to_copy = sorted(tier0_gold_paths | selected_raw_paths)
            for rel_p in paths_to_copy:
                src_note = source_by_rel.get(rel_p)
                if src_note is None or not src_note.path.is_file() or src_note.path.is_symlink():
                    continue
                dst_path = target_vault / rel_p
                reject_symlink_path(dst_path, stop_at=target_vault)
                if not dst_path.resolve().is_relative_to(target_root_res):
                    continue
                if is_resume_v and dst_path.exists():
                    continue
                ensure_private_dir(dst_path.parent)
                write_text_if_changed(dst_path, src_note.path.read_text(encoding="utf-8"))

        extracted_paths: set[str] = set()
        extracted_overrides: dict[str, Any] = {}
        cons, err_count, budget_hit = _run_extract_pipeline(
            convs,
            args,
            target_vault,
            local_meta,
            provider=provider,
            preserve_existing_reports=is_resume_v,
            written_paths_out=extracted_paths,
            content_overrides_out=extracted_overrides,
        )
        vault_extract_paths = extracted_paths | tier0_gold_paths | selected_raw_paths
        bundle_path = (
            out_dir / "penfield-bundle.zip"
            if explicit_out
            else (
                vault_dir.resolve().parent / "penfield-bundle.zip"
                if vault_dir.name == "vault"
                else out_dir / "penfield-bundle.zip"
            )
        )
        allow_partial = bool(getattr(args, "allow_partial", False))
        if (err_count > 0 or budget_hit) and not allow_partial:
            if want_bundle or want_api:
                reason_txt = (
                    "budget cap reached" if budget_hit else f"{err_count} extraction error(s)"
                )
                print(
                    f"error: refusing to write bundle or push partial extraction results "
                    f"({reason_txt}). Re-run to resume from cache or pass --allow-partial.",
                    file=sys.stderr,
                )
            return 1
        if want_bundle:
            bstats = build_bundle(
                target_vault,
                bundle_path,
                restrict_paths=vault_extract_paths,
                include_raw=include_raw,
                skip_if_empty=True,
                content_overrides=extracted_overrides or None,
            )
            if bstats.memories == 0:
                print(
                    "No distilled memories or native context items to bundle "
                    f"(skipped {bstats.skipped_ore} raw vault notes kept locally). "
                    "Nothing written to penfield-bundle.zip.",
                    file=sys.stderr,
                )
            else:
                ore_msg = (
                    f"; skipped {bstats.skipped_ore} raw notes kept in local vault/ only"
                    if bstats.skipped_ore
                    else ""
                )
                print(
                    f"Wrote Penfield bundle: {bundle_path} "
                    f"({bstats.memories} memories, {bstats.relationships} relationships, "
                    f"{bstats.artifacts} artifacts{ore_msg}).",
                    file=sys.stderr,
                )
        if want_api:
            from .ingest.bridge import push_vault

            try:
                rc = push_vault(
                    target_vault,
                    base_url=_resolve_base(args),
                    api_key=_resolve_penfield_api_key(args),
                    checkpoint_dir=getattr(args, "checkpoint_dir", None),
                    dry_run=bool(getattr(args, "dry_run", False)),
                    reset=bool(getattr(args, "reset", False)),
                    include_raw_conversations=include_raw,
                    restrict_paths=vault_extract_paths,
                    content_overrides=extracted_overrides or None,
                )
            except ValueError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 1
            if rc != 0:
                return rc
        if is_separate_out and job_path_v is not None and job_payload_v is not None:
            partial_info_v = (
                {
                    "damaged_files": [],
                    "saved_conversations": len(convs),
                    "failed_shards": 0,
                    "extraction_errors": err_count,
                }
                if (err_count > 0 or budget_hit)
                else None
            )
            _complete_output_job(job_path_v, job_payload_v, partial_info=partial_info_v)
        return 0 if (allow_partial or (err_count == 0 and not budget_hit)) else 1

    # Destination ownership check BEFORE parsing or mutating any files (unless dry-run/estimate)!
    job_mode = (
        "extract" if extract_mode else ("skill" if getattr(args, "skill", False) else "export")
    )
    job_fp = _compute_input_fingerprint(path, source, args, extract_mode=extract_mode)
    is_dry_or_est = bool(getattr(args, "dry_run", False)) or bool(
        getattr(args, "estimate_only", False)
    )
    if (want_vault or want_bundle or want_api) and not is_dry_or_est:
        # Validate occupied destination early (does not create files yet until after preflight!)
        from .util import reject_symlink_path

        reject_symlink_path(out_dir, check_all_ancestors=True)
        if out_dir.exists():
            if not out_dir.is_dir():
                raise SystemExit(f"error: output path exists and is not a directory: {out_dir}")
            if any(out_dir.iterdir()):
                job_file = meta_dir / "job.json"
                ok_resume = False
                if job_file.is_file() and not job_file.is_symlink():
                    try:
                        ej = json.loads(job_file.read_text(encoding="utf-8"))
                        ok_resume = (
                            isinstance(ej, dict)
                            and ej.get("status") == "in_progress"
                            and ej.get("input_fingerprint") == job_fp
                            and ej.get("mode") == job_mode
                        )
                    except (OSError, json.JSONDecodeError):
                        ok_resume = False
                if not ok_resume:
                    raise SystemExit(
                        f"error: refusing occupied destination {out_dir} without modifying "
                        "existing user files. Choose a fresh -o/--output-dir (or resume the "
                        "exact same interrupted job)."
                    )

    (
        conversations,
        archive_results,
        vault_kept,
        distill_results,
        distill_kept,
        drift_summary,
        archive_media,
        excluded_media_refs,
        raw_sources,
    ) = _parse_and_triage(path, source, args)

    from .output.vault import assign_stable_ids

    stable_id_by_obj: dict[int, str] = {
        id(c): sid for c, _imp, sid in assign_stable_ids(vault_kept)
    }
    for c_d, _s_d in distill_kept:
        if id(c_d) not in stable_id_by_obj:
            preset_sid = c_d.metadata.get("stable_id") if isinstance(c_d.metadata, dict) else None
            stable_id_by_obj[id(c_d)] = (
                preset_sid if isinstance(preset_sid, str) and preset_sid.strip() else c_d.id
            )

    if getattr(args, "dry_run", False):
        if getattr(args, "verbose", False):
            shown_res = distill_results if extract_mode else archive_results
            for r in shown_res[:20]:
                shown_title = (
                    "<excluded>" if r.conversation.do_not_remember else r.conversation.title[:60]
                )
                print(
                    f"  [{'keep' if r.keep else 'skip'}] {r.score:>5} {shown_title}",
                    file=sys.stderr,
                )
        if drift_summary.has_drift:
            from .drift import format_drift_notice

            print(format_drift_notice(drift_summary), file=sys.stderr)
        print("Dry run complete (no output written).", file=sys.stderr)
        return 0

    extract_provider = None
    convs_for_extract = [c for c, _s in distill_kept if c.kind == "conversation"]
    if getattr(args, "estimate_only", False):
        from .extractors.llm import get_provider

        est_provider = get_provider(
            getattr(args, "llm_provider", "openrouter"),
            getattr(args, "extract_model", None) or getattr(args, "llm_model", None),
        )
        _confirm_llm_spend(convs_for_extract, est_provider, args)
        return 0
    if extract_mode:
        from .extractors.budget import validate_budget_args
        from .extractors.llm import get_provider

        extract_provider = get_provider(args.llm_provider, args.extract_model or args.llm_model)
        extract_provider.budget = validate_budget_args(
            extract_provider,
            max_calls=getattr(args, "max_calls", None),
            max_cost=getattr(args, "max_cost", None),
        )
        if convs_for_extract:
            if not _confirm_llm_spend(convs_for_extract, extract_provider, args):
                return 0
            try:
                extract_provider.validate_credentials()
            except RuntimeError as exc:
                raise SystemExit(f"error: {exc}") from exc

    from .drift import format_drift_notice, write_drift_report
    from .output.bundle import build_bundle
    from .output.report import write_vault_reports
    from .output.vault import write_vault

    def _run_with_vault_dir(vdir: Path, *, is_temp_vault: bool = False) -> int:
        job_path: Path | None = None
        job_payload: dict[str, Any] | None = None
        is_resume = False
        if not is_temp_vault or want_bundle or want_api:
            is_resume, job_path, job_payload = _acquire_output_job(out_dir, job_fp, mode=job_mode)
            if is_resume:
                print(f"Resuming interrupted {job_mode} job in {out_dir} ...", file=sys.stderr)

        run_meta_dir = (
            meta_dir
            if (not is_temp_vault or bool(archive_media) or drift_summary.has_drift)
            else (vdir.parent / "meta")
        )
        effective_vault_kept = list(vault_kept)
        if getattr(args, "skill", False):
            existing_v_ids = {id(c) for c, _s in effective_vault_kept}
            for c_d, imp_d in distill_kept:
                if id(c_d) not in existing_v_ids:
                    effective_vault_kept.append((c_d, imp_d))
                    existing_v_ids.add(id(c_d))

        failed_shards = [c for c in conversations if c.id.startswith("parse-error::")]
        saved_conv_count = sum(
            1
            for c, _ in effective_vault_kept
            if c.kind == "conversation"
            and not c.id.startswith(("parse-error::", "record-parse-error::"))
        )
        allow_partial = bool(getattr(args, "allow_partial", False))

        stats = write_vault(
            effective_vault_kept,
            conversations,
            archive_results,
            vdir,
            tag_prefix=args.tag_prefix,
            write_media_manifest=None,
            meta_dir=run_meta_dir,
            archive_media=archive_media,
            excluded_media_refs=excluded_media_refs,
            init_obsidian=bool(getattr(args, "init_obsidian", False)),
            write_reports=True,
            preserve_existing_reports=is_resume,
            is_temp_vault=is_temp_vault,
            allow_remote_images=bool(getattr(args, "allow_remote_images", False)),
        )
        if drift_summary.has_drift:
            write_drift_report(drift_summary, run_meta_dir)
            print(format_drift_notice(drift_summary), file=sys.stderr)
        if want_vault:
            media_note = (
                f"; media refs: {stats.media_refs} -> {run_meta_dir / 'media_manifest.json'}"
                if stats.media_refs
                else ""
            )
            print(
                f"Wrote {stats.files_written} notes to {vdir} "
                f"(types: {stats.by_type}; relationships: {stats.relationships_written}; "
                f"skipped: {stats.skipped}{media_note}).",
                file=sys.stderr,
            )

        extract_err_count = 0
        budget_hit = False
        extracted_paths: set[str] = set()
        extracted_overrides: dict[str, Any] = {}
        if extract_mode and convs_for_extract:
            from dataclasses import replace as dc_replace

            convs_with_stable_ids = [
                dc_replace(c, id=stable_id_by_obj.get(id(c), c.id)) for c in convs_for_extract
            ]
            _cons, extract_err_count, budget_hit = _run_extract_pipeline(
                convs_with_stable_ids,
                args,
                vdir,
                run_meta_dir,
                provider=extract_provider,
                preserve_existing_reports=is_resume,
                written_paths_out=extracted_paths,
                content_overrides_out=extracted_overrides,
            )
        elif extract_mode:
            print(
                "0 conversations matched distillation triage; skipping LLM calls.",
                file=sys.stderr,
            )

        if getattr(args, "skill", False):
            from .output.skill import write_skill_pack

            distill_obj_ids = {id(c) for c, _s in distill_kept if c.kind == "conversation"}
            skill_allocated = [
                item
                for item in stats.allocated_items
                if item[0].kind == "conversation" and id(item[0]) in distill_obj_ids
            ]
            active_srcs = set(raw_sources) or {c.source for c in conversations if c.source}
            sk = write_skill_pack(
                out_dir,
                vdir,
                distill_kept,
                batch_char_budget=int(getattr(args, "batch_chars", 40_000)),
                allocated_slugs=stats.allocated_slugs,
                allocated_items=skill_allocated,
                active_sources=active_srcs,
            )
            print(
                f"Wrote Agent Skill pack: {sk.skill_md} + {sk.agents_md} + "
                f"{sk.batches_written} batch(es) ({sk.conversations_staged} conversations).\n"
                "Note: Your chosen coding agent will process staged batches using that agent's "
                "configured local or cloud model provider.",
                file=sys.stderr,
            )

        # Report damaged / oversized shards cleanly before bundle/push.
        too_large_names: list[str] = []
        corrupt_names: list[str] = []
        for fs in failed_shards:
            fname = str(fs.metadata.get("source_file") or fs.id.removeprefix("parse-error::"))
            if fs.metadata.get("shard_error_kind") == "too_large":
                too_large_names.append(fname)
            else:
                corrupt_names.append(fname)

        is_partial = bool(failed_shards) or (extract_mode and (extract_err_count > 0 or budget_hit))
        if failed_shards:
            prefix = "Warning (partial export):" if allow_partial else "error:"
            if corrupt_names:
                files_str = ", ".join(corrupt_names)
                print(
                    f"{prefix} damaged/corrupt export file(s): {files_str} "
                    f"({saved_conv_count} conversation(s) saved from intact files). "
                    "Please download the export again from your provider"
                    + (
                        "."
                        if allow_partial
                        else (
                            ", or re-run the same command with --allow-partial to keep "
                            "partial results."
                        )
                    ),
                    file=sys.stderr,
                )
            if too_large_names:
                files_str = ", ".join(too_large_names)
                print(
                    f"{prefix} export file(s) exceeded non-streaming size limit: {files_str} "
                    f"({saved_conv_count} conversation(s) saved). Install "
                    "'penfield-liberate[large]' for streaming JSON support and re-run the same "
                    "command to resume" + ("." if allow_partial else " (or pass --allow-partial)."),
                    file=sys.stderr,
                )

        if is_partial and not allow_partial:
            if extract_mode and (extract_err_count > 0 or budget_hit) and (want_bundle or want_api):
                reason_txt = (
                    "budget cap reached"
                    if budget_hit
                    else f"{extract_err_count} extraction error(s)"
                )
                print(
                    f"error: refusing to write bundle or push partial extraction results "
                    f"({reason_txt}). Re-run to resume from cache or pass --allow-partial.",
                    file=sys.stderr,
                )
            return 1

        partial_info: dict[str, Any] | None = None
        if is_partial and allow_partial:
            partial_info = {
                "damaged_files": corrupt_names + too_large_names,
                "saved_conversations": saved_conv_count,
                "failed_shards": len(failed_shards),
                "extraction_errors": extract_err_count,
            }
            if want_vault:
                write_vault_reports(
                    vdir,
                    preserve_existing=False,
                    partial_info=partial_info,
                )

        current_run_paths = stats.written_paths | extracted_paths
        include_raw = bool(getattr(args, "include_raw_conversations", False))

        bundle_zip = out_dir / "penfield-bundle.zip"
        if want_bundle:
            existed_before = bundle_zip.exists()
            bstats = build_bundle(
                vdir,
                bundle_zip,
                restrict_paths=current_run_paths,
                include_raw=include_raw,
                skip_if_empty=True,
                content_overrides=extracted_overrides or None,
            )
            if bstats.memories == 0:
                print(
                    f"Skipped empty penfield-bundle.zip: raw transcripts ({bstats.skipped_ore} "
                    f"notes) were kept locally in {vdir}. Run 'penfield-liberate extract' or "
                    "'export --skill' to distill memories, or pass --include-raw-conversations.",
                    file=sys.stderr,
                )
                if existed_before:
                    print(
                        f"Note: existing {bundle_zip} was NOT modified.",
                        file=sys.stderr,
                    )
            else:
                ore_msg = (
                    f"; skipped {bstats.skipped_ore} raw transcripts/artifacts/project docs kept "
                    "in local vault/ only"
                    if bstats.skipped_ore
                    else ""
                )
                print(
                    f"Wrote Penfield bundle: {bundle_zip} "
                    f"({bstats.memories} memories, {bstats.relationships} relationships, "
                    f"{bstats.artifacts} artifacts{ore_msg}).",
                    file=sys.stderr,
                )

        if want_api:
            base = _resolve_base(args)
            from .ingest.bridge import push_vault

            eff_ckpt = getattr(args, "checkpoint_dir", None)
            if eff_ckpt is None and is_temp_vault:
                eff_ckpt = out_dir / ".penfield-checkpoint"
            try:
                rc = push_vault(
                    vdir,
                    base_url=base,
                    api_key=_resolve_penfield_api_key(args),
                    checkpoint_dir=eff_ckpt,
                    dry_run=bool(getattr(args, "dry_run", False)),
                    reset=bool(getattr(args, "reset", False)),
                    include_raw_conversations=include_raw,
                    restrict_paths=current_run_paths,
                    content_overrides=extracted_overrides or None,
                )
            except ValueError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 1
            if rc != 0:
                return rc

        if job_path is not None and job_payload is not None:
            _complete_output_job(job_path, job_payload, partial_info=partial_info)
        return 0

    if want_vault:
        return _run_with_vault_dir(out_dir / "vault", is_temp_vault=False)

    with tempfile.TemporaryDirectory(prefix="liberate-vault-") as tmp:
        return _run_with_vault_dir(Path(tmp).resolve() / "vault", is_temp_vault=True)


def _cmd_verify(args, *, force_fix: bool = False, force_consolidate: bool = False) -> int:
    from .verify import verify_vault

    vault_dir = _resolve_vault_dir(args.vault)
    fix = force_fix or bool(getattr(args, "fix", False))
    consolidate_flag = force_consolidate or bool(getattr(args, "consolidate", False))
    rep = verify_vault(vault_dir, fix=fix, rebuild_reports=consolidate_flag)
    if args.json:
        print(json.dumps(rep.to_dict(), indent=2))
    else:
        status = "OK" if rep.ok else "FAILED"
        print(
            f"Verify [{status}]: {rep.notes_checked} notes checked, "
            f"{rep.files_repaired} repaired, {len(rep.errors)} error(s), "
            f"{len(rep.warnings)} warning(s)."
        )
        for iss in rep.issues:
            print(f"  [{iss.severity.upper()}] {iss.path}: {iss.code} — {iss.message}")
    return 0 if rep.ok else 1


def _cmd_bundle(args) -> int:
    from .output.bundle import build_bundle
    from .util import resolve_output_root

    vault_dir = _resolve_vault_dir(args.vault)
    if args.output:
        raw_out = Path(args.output).expanduser()
        zip_path = resolve_output_root(raw_out.parent) / raw_out.name
    else:
        zip_path = vault_dir.resolve().parent / "penfield-bundle.zip"
    include_raw = bool(getattr(args, "include_raw_conversations", False))
    bstats = build_bundle(vault_dir, zip_path, include_raw=include_raw, skip_if_empty=True)
    if bstats.memories == 0:
        print(
            "error: No distilled memories or native context items found in vault "
            f"({bstats.skipped_ore} raw conversations/artifacts/project docs skipped). "
            f"Run 'penfield-liberate extract {vault_dir}' or 'export --skill' first, or pass "
            "--include-raw-conversations.",
            file=sys.stderr,
        )
        return 1
    ore_msg = (
        f", {bstats.skipped_ore} raw notes kept in local vault/ only" if bstats.skipped_ore else ""
    )
    print(
        f"Built Penfield bundle: {zip_path} "
        f"({bstats.memories} memories, {bstats.relationships} relationships, "
        f"{bstats.artifacts} artifacts, {bstats.skipped} skipped{ore_msg})."
    )
    return 0


def _cmd_push(args) -> int:
    from .ingest.bridge import push_bundle_zip, push_vault

    target = Path(args.target).expanduser()
    if target.is_symlink():
        raise SystemExit(f"error: refusing symlinked push target: {target}")
    if not target.exists():
        raise SystemExit(f"error: target not found: {target}")
    base = _resolve_base(args)
    include_raw = bool(getattr(args, "include_raw_conversations", False))
    try:
        if target.is_file() and target.suffix.lower() == ".zip":
            return push_bundle_zip(
                target,
                base_url=base,
                api_key=_resolve_penfield_api_key(args),
                checkpoint_dir=getattr(args, "checkpoint_dir", None),
                dry_run=bool(getattr(args, "dry_run", False)),
                reset=bool(getattr(args, "reset", False)),
                include_raw_conversations=include_raw,
            )
        if target.is_dir():
            vault_dir = _resolve_vault_dir(target)
            return push_vault(
                vault_dir,
                base_url=base,
                api_key=_resolve_penfield_api_key(args),
                checkpoint_dir=getattr(args, "checkpoint_dir", None),
                dry_run=bool(getattr(args, "dry_run", False)),
                reset=bool(getattr(args, "reset", False)),
                include_raw_conversations=include_raw,
            )
        raise SystemExit(f"error: expected a vault directory or .zip bundle: {target}")
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    _reject_removed_api_key_flag(raw_argv)

    try:
        # Canonical subcommand parser handles --help/-h/empty argv and all subcommands.
        if not raw_argv or raw_argv[0] in _SUBCOMMANDS or raw_argv[0] in ("-h", "--help"):
            args = build_subcommand_parser().parse_args(raw_argv)
            cmd = args.command
            if cmd == "inspect":
                return _cmd_inspect(args)
            if cmd == "export":
                return _cmd_export(args, extract_mode=False)
            if cmd == "extract":
                return _cmd_export(args, extract_mode=True)
            if cmd == "verify":
                return _cmd_verify(args)
            if cmd == "consolidate":
                return _cmd_verify(args, force_fix=True, force_consolidate=True)
            if cmd == "bundle":
                return _cmd_bundle(args)
            if cmd == "push":
                return _cmd_push(args)

        # Backwards-compatible top-level CLI (`penfield-liberate <export> [flags]`, auth).
        args = build_parser().parse_args(raw_argv)
        if getattr(args, "all_origins", False) and not getattr(args, "logout", False):
            raise SystemExit("error: --all-origins can only be used with --logout.")
        if args.login or args.logout or args.auth_status:
            n_auth_modes = sum(bool(x) for x in (args.login, args.logout, args.auth_status))
            if n_auth_modes > 1:
                raise SystemExit(
                    "error: --login, --logout, and --auth-status are mutually exclusive."
                )
            if getattr(args, "estimate_only", False):
                raise SystemExit(
                    "error: --estimate-only cannot be combined with --login, --logout, "
                    "or --auth-status."
                )
            if getattr(args, "dry_run", False):
                raise SystemExit(
                    "error: --dry-run cannot be combined with --login, --logout, or --auth-status."
                )
            from .ingest import bridge

            return bridge.handle_auth_command(args, _resolve_base(args))

        return _cmd_export(args, extract_mode=(args.mode == "extract"))
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc
    except ModuleNotFoundError as exc:
        if exc.name == "httpx":
            raise SystemExit(
                "error: optional dependency 'httpx' is required for automated LLM extraction.\n"
                "  Install from a local clone: pip install -e '.[extract]'\n"
                "  Or from GitHub: pip install 'penfield-liberate[extract] @ "
                "git+https://github.com/penfieldlabs/penfield-liberate.git@v0.1.0'"
            ) from exc
        raise


if __name__ == "__main__":
    raise SystemExit(main())
