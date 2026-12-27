#!/usr/bin/env python3
"""Zero-content structural schema dumper for AI export archives.

Pure Python standard library — 100% offline (zero network imports, zero external deps).
Designed so you can read the entire file in 60 seconds before running it on a private
ChatGPT/Claude export or download manifest and safely sharing the output in a bug report.

Guarantees:
- Rejects symlinks (top-level input, ancestor directories, directory entries, and ZIP members).
- Enforces streaming ZIP member-count, compression-ratio, per-file byte, and aggregate byte
  caps (never unbounded ``zf.read()`` or ``read_bytes()``).
- Prints exact names ONLY for known export system filenames (strict numeric shard regex);
  all other files are anonymized as ``<file:ext=.pdf,bytes=N>``.
- Skips descending into opaque/third-party/tool-payload keys, collapses keys in dynamic maps
  to ``<key>``, and rejects any non-identifier dict key (``/``, ``@``, ``://``, whitespace).
- Replaces EVERY string value with ``<str:len=N>``; URLs emit ``host=...`` ONLY at shallow
  depth (``<= 3``) inside validated manifest files (``manifest.json`` / ``export_manifest.json``),
  with query keys restricted to known signing parameter names. Everywhere else, URLs emit
  ``<url:scheme=...,path_segments=N>`` (zero hostnames, zero browsing history).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.parse
import zipfile
from pathlib import Path
from typing import Any

_KNOWN_SYSTEM_FILES = frozenset(
    {
        "manifest.json",
        "conversations.json",
        "projects.json",
        "memories.json",
        "users.json",
        "user.json",
        "user_settings.json",
        "group_chats.json",
        "library_files.json",
        "export_manifest.json",
        "conversation_asset_file_names.json",
        "message_feedback.json",
        "shared_conversations.json",
        "login_history.json",
        "artifacts.json",
        "channel_session_transcripts.json",
        "agents.json",
        "channels.json",
        "messages.json",
        "memberships.json",
        "time_spent.json",
    }
)
_MANIFEST_HOST_ALLOW_FILES = frozenset({"manifest.json", "export_manifest.json"})
_MANIFEST_STRUCT_KEYS = frozenset(
    {
        "data_files",
        "exports",
        "batches",
        "downloads",
        "download_urls",
        "export_urls",
        "urls",
        "export_url",
        "download_url",
    }
)
_SAFE_QUERY_KEYS = frozenset(
    {"sig", "signature", "expires", "token", "key-pair-id", "policy", "part", "batch", "format"}
)
_SAFE_QUERY_PREFIXES = ("x-goog-", "x-amz-")
_OPAQUE_KEYS = frozenset(
    {
        "content_references",
        "structured_content",
        "display_content",
        "serialization_metadata",
        "search_result_groups",
        "image_results",
        "aggregate_result",
        "safe_urls",
        "citations",
        "announcements",
        "beta_settings",
    }
)
_DYNAMIC_MAP_KEYS = frozenset({"mapping", "project_memories", "conversations_memory"})
_DYNAMIC_MAP_FILES = frozenset({"conversation_asset_file_names.json", "memories.json"})
_JUNK_BASENAMES = frozenset({".ds_store", "thumbs.db", "desktop.ini"})

_SHARD_RE = re.compile(r"^(conversations|projects)-\d+\.json$")
_SAFE_EXT_RE = re.compile(r"^\.[a-z0-9]{1,8}$")
_SCHEMA_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,48}$")
_UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{6,}", re.I)
_HEX_LONG_RE = re.compile(r"^[0-9a-f]{16,}$", re.I)

_MAX_DEPTH = 14
_MAX_MANIFEST_HOST_BYTES = 256 * 1024
_MAX_ZIP_MEMBERS = 200_000
_MAX_COMPRESSION_RATIO = 500.0
_MAX_FILE_BYTES = 50 * 1024 * 1024  # 50 MiB per JSON file
_MAX_TOTAL_BYTES = 200 * 1024 * 1024  # 200 MiB aggregate across archive
_READ_CHUNK_BYTES = 64 * 1024


def _is_junk_path(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/").lstrip("/")
    parts = [p for p in norm.split("/") if p]
    if not parts:
        return True
    if any(p == "__MACOSX" for p in parts):
        return True
    base = parts[-1]
    return base.startswith("._") or base.lower() in _JUNK_BASENAMES


def _safe_ext(filename: str) -> str:
    raw_ext = Path(filename).suffix.lower()
    if raw_ext and _SAFE_EXT_RE.fullmatch(raw_ext):
        return raw_ext
    return "none" if not raw_ext else ".other"


def _is_known_system_path(rel_path: str) -> str | None:
    """Return safe canonical inventory label for known export files, else None."""
    norm = rel_path.replace("\\", "/").lstrip("/")
    parts = [p for p in norm.split("/") if p]
    if not parts:
        return None
    base = parts[-1].lower()
    if len(parts) >= 2 and parts[-2].lower() in ("light_metadata", "artifacts"):
        if base in _KNOWN_SYSTEM_FILES:
            return f"{parts[-2].lower()}/{base}"
    if len(parts) >= 3 and parts[-3].lower() == "reflections" and base == "time_spent.json":
        return "reflections/<id>/time_spent.json"
    if len(parts) >= 2 and parts[-2].lower() == "claude_code_cloud" and base in _KNOWN_SYSTEM_FILES:
        return f"claude_code_cloud/{base}"
    if (
        len(parts) >= 3
        and parts[-3].lower() == "claude_code_cloud"
        and parts[-2].lower() == "channels"
        and base in _KNOWN_SYSTEM_FILES
    ):
        return f"claude_code_cloud/channels/{base}"
    if base in _KNOWN_SYSTEM_FILES:
        return base
    shard_m = _SHARD_RE.fullmatch(base)
    if shard_m:
        return f"{shard_m.group(1)}-<N>.json"
    if (
        len(parts) >= 2
        and parts[-2].lower() in ("design_chats", "projects")
        and base.endswith(".json")
    ):
        return f"{parts[-2].lower()}/<id>.json"
    return None


def _is_opaque_key(key: str) -> bool:
    if key.startswith(("file-", "file_", "sediment://", "file-service://")):
        return True
    if _UUID_RE.search(key) or _HEX_LONG_RE.match(key):
        return True
    return (
        "_" not in key
        and len(key) >= 12
        and any(c.islower() for c in key)
        and any(c.isupper() for c in key)
        and any(c.isdigit() for c in key)
    )


def _safe_dict_key(raw_key: str, *, collapse_all: bool = False) -> str:
    """Emit ONLY conservative schema identifier keys; collapse dynamic/unsafe keys."""
    if collapse_all:
        return "<key>"
    if _is_opaque_key(raw_key):
        return "<id>"
    if any(ch in raw_key for ch in ("/", "@", ":", " ", "\t", "\n", ".")):
        return "<key>"
    if not _SCHEMA_KEY_RE.fullmatch(raw_key):
        return "<key>"
    return raw_key


def _safe_query_key(qkey: str) -> str:
    low = qkey.strip().lower()
    if low in _SAFE_QUERY_KEYS or any(low.startswith(p) for p in _SAFE_QUERY_PREFIXES):
        return qkey.strip()
    return "<param>"


def _anonymize_string(value: str, *, include_host: bool = False) -> str:
    """Replace EVERY string with length metadata or redacted URL structure (ZERO user text)."""
    stripped = value.strip()
    if stripped.startswith(("http://", "https://")):
        try:
            parsed = urllib.parse.urlparse(stripped)
        except ValueError:
            return f"<str:len={len(value)}>"
        scheme = parsed.scheme.lower()
        segs = [s for s in parsed.path.split("/") if s]
        if include_host:
            host = (parsed.hostname or "").lower()
            qkeys = sorted(
                {
                    _safe_query_key(k)
                    for k, _ in urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
                }
            )
            return (
                f"<url:scheme={scheme},host={host},path_segments={len(segs)},"
                f"query_keys={json.dumps(qkeys)}>"
            )
        return f"<url:scheme={scheme},path_segments={len(segs)}>"
    return f"<str:len={len(value)}>"


def _skeletonize_value(
    obj: Any,
    depth: int = 0,
    *,
    allow_manifest_hosts: bool = False,
    collapse_map_keys: bool = False,
    in_tool_call: bool = False,
) -> Any:
    """Convert a JSON value into a zero-content structural representation."""
    if depth > _MAX_DEPTH:
        return "<max_depth>"
    if obj is None:
        return "null"
    if isinstance(obj, bool):
        return "bool"
    if isinstance(obj, int):
        return "int"
    if isinstance(obj, float):
        return "float"
    if isinstance(obj, str):
        return _anonymize_string(obj, include_host=(allow_manifest_hosts and depth <= 3))
    if isinstance(obj, list):
        merged_item: Any = None
        for item in obj:
            skel = _skeletonize_value(
                item,
                depth + 1,
                allow_manifest_hosts=allow_manifest_hosts,
                collapse_map_keys=collapse_map_keys,
                in_tool_call=False,
            )
            merged_item = skel if merged_item is None else _merge_skeletons(merged_item, skel)
        return {"_list_len": len(obj), "_item": merged_item}
    if isinstance(obj, dict):
        btype = obj.get("type")
        is_tool_block = in_tool_call or (
            isinstance(btype, str) and btype in ("tool_use", "tool_call", "tool_result")
        )
        out: dict[str, Any] = {}
        for k, v in obj.items():
            raw_k = str(k)
            ks = _safe_dict_key(raw_k, collapse_all=collapse_map_keys)
            if raw_k in _OPAQUE_KEYS:
                val_skel: Any = "<opaque>"
            elif is_tool_block and raw_k in ("input", "arguments", "content"):
                val_skel = "<opaque_tool_payload>"
            elif raw_k in ("toolCall", "tool_call") and isinstance(v, dict):
                val_skel = _skeletonize_value(
                    v,
                    depth + 1,
                    allow_manifest_hosts=allow_manifest_hosts,
                    collapse_map_keys=collapse_map_keys,
                    in_tool_call=True,
                )
            else:
                child_collapse = collapse_map_keys or (
                    raw_k in _DYNAMIC_MAP_KEYS and isinstance(v, (dict, list))
                )
                val_skel = _skeletonize_value(
                    v,
                    depth + 1,
                    allow_manifest_hosts=allow_manifest_hosts,
                    collapse_map_keys=child_collapse,
                    in_tool_call=False,
                )
            out[ks] = val_skel if ks not in out else _merge_skeletons(out[ks], val_skel)
        return out
    return type(obj).__name__


def _merge_skeletons(a: Any, b: Any) -> Any:
    """Merge two zero-content skeletons with counts/type unions."""
    if a == b:
        return a
    if isinstance(a, dict) and isinstance(b, dict):
        if "_list_len" in a and "_list_len" in b:
            a_len = int(a["_list_len"])
            b_len = int(b["_list_len"])
            a_min = a["_min_len"] if isinstance(a.get("_min_len"), int) else a_len
            b_min = b["_min_len"] if isinstance(b.get("_min_len"), int) else b_len
            a_max = a["_max_len"] if isinstance(a.get("_max_len"), int) else a_len
            b_max = b["_max_len"] if isinstance(b.get("_max_len"), int) else b_len
            a_cnt = a["_list_count"] if isinstance(a.get("_list_count"), int) else 1
            b_cnt = b["_list_count"] if isinstance(b.get("_list_count"), int) else 1
            return {
                "_list_count": a_cnt + b_cnt,
                "_min_len": min(a_min, b_min),
                "_max_len": max(a_max, b_max),
                "_list_len": a_len + b_len,
                "_item": (
                    b["_item"]
                    if a["_item"] is None
                    else (
                        a["_item"]
                        if b["_item"] is None
                        else _merge_skeletons(a["_item"], b["_item"])
                    )
                ),
            }
        if (
            "_list_len" not in a
            and "_list_len" not in b
            and "_union" not in a
            and "_union" not in b
        ):
            merged = dict(a)
            for k, v in b.items():
                merged[k] = v if k not in merged else _merge_skeletons(merged[k], v)
            return merged
    if isinstance(a, str) and isinstance(b, str):
        if a.startswith("<str:") and b.startswith("<str:"):
            return "<str>"
    items: list[Any] = []
    for x in (a, b):
        if isinstance(x, dict) and "_union" in x:
            for u in x["_union"]:
                if u not in items:
                    items.append(u)
        elif x not in items:
            items.append(x)
    return {"_union": items}


def _reject_symlink(path: Path) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing symlink path: {path}")
    for parent in path.parents:
        if parent.is_symlink():
            raise ValueError(f"Refusing symlink ancestor directory: {parent}")


def _is_zip_symlink(info: zipfile.ZipInfo) -> bool:
    return ((info.external_attr >> 16) & 0o170000) == 0o120000


def _read_bounded_stream(
    fh: Any,
    budget: dict[str, int],
    *,
    max_file_bytes: int = _MAX_FILE_BYTES,
    max_total_bytes: int = _MAX_TOTAL_BYTES,
) -> bytes:
    chunks: list[bytes] = []
    file_total = 0
    while True:
        chunk = fh.read(_READ_CHUNK_BYTES)
        if not chunk:
            break
        file_total += len(chunk)
        budget["bytes"] += len(chunk)
        if file_total > max_file_bytes:
            raise ValueError(f"JSON file exceeds per-file byte limit ({max_file_bytes} bytes).")
        if budget["bytes"] > max_total_bytes:
            raise ValueError(f"Archive exceeds aggregate byte limit ({max_total_bytes} bytes).")
        chunks.append(chunk)
    return b"".join(chunks)


def _is_validated_manifest_json(base_label: str, parsed: Any, raw_len: int) -> bool:
    if raw_len > _MAX_MANIFEST_HOST_BYTES or base_label not in _MANIFEST_HOST_ALLOW_FILES:
        return False
    return isinstance(parsed, dict) and bool(_MANIFEST_STRUCT_KEYS.intersection(parsed.keys()))


def dump_skeleton(
    target: Path,
    *,
    max_file_bytes: int = _MAX_FILE_BYTES,
    max_total_bytes: int = _MAX_TOTAL_BYTES,
    max_members: int = _MAX_ZIP_MEMBERS,
    max_ratio: float = _MAX_COMPRESSION_RATIO,
) -> dict[str, Any]:
    """Produce a zero-content inventory + merged JSON schema skeleton for *target*."""
    p = Path(target)
    _reject_symlink(p)
    if not p.exists():
        raise FileNotFoundError(f"Path not found: {p}")

    inventory: list[str] = []
    schemas: dict[str, Any] = {}
    schema_counts: dict[str, int] = {}
    budget = {"bytes": 0}

    def _record_json(label: str, raw_bytes: bytes) -> None:
        try:
            parsed = json.loads(raw_bytes.decode("utf-8-sig"))
        except Exception:  # noqa: BLE001
            schemas[label] = "<invalid_json>"
            return
        base_label = label.rsplit("/", 1)[-1].lower()
        allow_hosts = _is_validated_manifest_json(base_label, parsed, len(raw_bytes))
        collapse_root_map = base_label in _DYNAMIC_MAP_FILES and isinstance(parsed, dict)
        skel = _skeletonize_value(
            parsed,
            allow_manifest_hosts=allow_hosts,
            collapse_map_keys=collapse_root_map,
        )
        schema_counts[label] = schema_counts.get(label, 0) + 1
        schemas[label] = skel if label not in schemas else _merge_skeletons(schemas[label], skel)

    if p.is_file() and p.suffix.lower() == ".json":
        known = _is_known_system_path(p.name)
        label = known or f"<file:ext=.json,bytes={p.stat().st_size}>"
        inventory.append(label)
        with open(p, "rb") as fh:
            raw = _read_bounded_stream(
                fh, budget, max_file_bytes=max_file_bytes, max_total_bytes=max_total_bytes
            )
        _record_json(label, raw)
    elif p.is_file() and zipfile.is_zipfile(p):
        with zipfile.ZipFile(p, "r") as zf:
            infos = zf.infolist()
            if len(infos) > max_members:
                raise ValueError(f"ZIP exceeds maximum member limit ({max_members}).")
            for info in infos:
                if info.is_dir() or _is_junk_path(info.filename):
                    continue
                if _is_zip_symlink(info):
                    raise ValueError(f"Refusing symlink member in ZIP: {info.filename}")
                known = _is_known_system_path(info.filename)
                if known:
                    inventory.append(known)
                    if known.endswith(".json"):
                        if (
                            info.compress_size > 0
                            and info.file_size > 1_048_576
                            and info.file_size / info.compress_size > max_ratio
                        ):
                            raise ValueError(
                                f"Suspicious compression ratio on ZIP member ({known})."
                            )
                        if info.file_size > max_file_bytes:
                            raise ValueError(
                                f"ZIP member {known} exceeds byte limit ({max_file_bytes})."
                            )
                        with zf.open(info, "r") as zfh:
                            raw = _read_bounded_stream(
                                zfh,
                                budget,
                                max_file_bytes=max_file_bytes,
                                max_total_bytes=max_total_bytes,
                            )
                        _record_json(known, raw)
                else:
                    inventory.append(
                        f"<file:ext={_safe_ext(info.filename)},bytes={info.file_size}>"
                    )
    elif p.is_dir():
        root = p.resolve()
        for entry in sorted(root.rglob("*")):
            if entry.is_symlink():
                raise ValueError(f"Refusing symlink inside directory: {entry}")
            if not entry.is_file():
                continue
            rel = entry.relative_to(root).as_posix()
            if _is_junk_path(rel):
                continue
            known = _is_known_system_path(rel)
            if known:
                inventory.append(known)
                if known.endswith(".json"):
                    with open(entry, "rb") as fh:
                        raw = _read_bounded_stream(
                            fh,
                            budget,
                            max_file_bytes=max_file_bytes,
                            max_total_bytes=max_total_bytes,
                        )
                    _record_json(known, raw)
            else:
                inventory.append(f"<file:ext={_safe_ext(entry.name)},bytes={entry.stat().st_size}>")
    else:
        raise ValueError(f"Unsupported input (expected .json, .zip, or directory): {p}")

    return {
        "schema_skeleton_version": 1,
        "inventory": sorted(inventory),
        "file_counts": schema_counts,
        "schemas": schemas,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Dump a zero-content structural schema skeleton of an AI export or manifest."
    )
    parser.add_argument("path", help="Path to a .json file, .zip archive, or extracted directory.")
    args = parser.parse_args(argv)
    try:
        result = dump_skeleton(Path(args.path).expanduser())
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
