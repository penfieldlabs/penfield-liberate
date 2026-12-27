"""Structural fingerprint of an export, for drift detection (ADR-0014).

A fingerprint records the *shape* of an export — key paths, value types, and
format-constant enum values — with NO content and NO PII:

- key names and types are format-defined (safe)
- enum values are collected only for an allowlist of format-constant fields
  (content_type, block type, role, sender, model_slug, ...) and passed through a
  safety filter (short, no email/uuid/free-text)
- tool_use names are BUCKETED: recognized artifact mechanisms are named; every other
  tool name is dropped (count only) so we never reveal which integrations a user had.
  A boolean flags "an unrecognized tool carried a large payload" — a privacy-safe
  signal that a NEW artifact mechanism may exist.
- file names are reduced to patterns (digits -> N, uuids -> UUID).

The committed baseline is the union of fingerprints over the real exports we have.
Future exports are diffed against it; anything added/removed/changed is drift.
"""

from __future__ import annotations

import json as _json
import re
from collections import defaultdict
from pathlib import Path as _Path

from .archive import Archive

_BASELINE_PATH = _Path(__file__).resolve().parent / "data" / "format_baseline.json"


def load_baseline() -> dict:
    """Load the packaged format baseline (the committed source of truth)."""
    return _json.loads(_BASELINE_PATH.read_text(encoding="utf-8"))


# format-constant enum fields whose VALUES are safe to record
ENUM_FIELDS = {
    "content_type",
    "type",
    "role",
    "sender",
    "recipient",
    "status",
    "memory_type",
    "relationship_type",
    "rating",
    "language",
    "file_type",
    "mime_type",
    "mimeType",
    "model_slug",
    "default_model_slug",
}
# canonical artifact-producing mechanisms we recognize (everything else is bucketed)
ARTIFACT_MECHANISMS = {
    "create_file",
    "make_file",
    "write_file",
    "str_replace",
    "edit_file",
    "artifacts",
    "artifact",
}
_PAYLOAD_KEYS = ("file_text", "widget_code", "content", "source", "code")
_PAYLOAD_MIN = 500
# render/citation/widget blobs: record presence but never descend (third-party render
# schemas — noisy, interest-revealing, and irrelevant to conversation-format drift)
OPAQUE_KEYS = {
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
    "project_memories",
    "logical_files",
}
_MAX_DEPTH = 14
_DYNAMIC_MAP_KEYS = frozenset(
    {
        "conversations_memory",
        "project_memories",
        "conversation_asset_file_names",
    }
)
_URL_RE = re.compile(r"https?://\S+", re.I)
_JUNK = {".ds_store", "thumbs.db", "desktop.ini"}  # OS cruft, not part of any export format

# dashed-hex id (covers standard uuids and uuid7-style 8-4-4-4-{6,} variants)
_UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{6,}", re.I)
_HEXLONG_RE = re.compile(r"^[0-9a-f]{16,}$", re.I)
_EMAIL_RE = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")
_DIGITS_RE = re.compile(r"\d+")


def _safe_enum(value) -> str | None:
    """Allow only short format-constant strings; reject anything that smells like data."""
    if not isinstance(value, str):
        return None
    v = value.strip()
    if not v or len(v) > 40:
        return None
    if _EMAIL_RE.search(v) or _UUID_RE.search(v) or _HEXLONG_RE.match(v):
        return None
    return v


def _pattern(basename: str) -> str:
    b = _UUID_RE.sub("UUID", basename)
    b = re.sub(r"[A-Za-z0-9]{16,}", "ID", b)  # collapse opaque tokens (file ids, hashes)
    b = _DIGITS_RE.sub("N", b)
    return b.lower()


def _is_id_key(k: str) -> bool:
    """True if a dict key is an opaque id (so we collapse it to {*} instead of leaking it)."""
    if k.startswith("file-") or k.startswith("file_"):
        return True
    if _UUID_RE.search(k):
        return True
    # base62-ish random token: mixed case + digit, no underscore, long
    if (
        "_" not in k
        and len(k) >= 12
        and any(c.islower() for c in k)
        and any(c.isupper() for c in k)
        and any(c.isdigit() for c in k)
    ):
        return True
    return False


class _FP:
    def __init__(self):
        self.files: set[str] = set()
        self.dirs: set[str] = set()
        self.paths: dict[str, set[str]] = defaultdict(set)
        self.enums: dict[str, set[str]] = defaultdict(set)
        self.mechanisms: set[str] = set()
        self.other_tool_use = False
        self.unrecognized_payload = False  # potential undocumented artifact mechanism

    def to_dict(self) -> dict:
        return {
            "files": sorted(self.files),
            "dirs": sorted(self.dirs),
            "paths": {k: sorted(v) for k, v in sorted(self.paths.items())},
            "enums": {k: sorted(v) for k, v in sorted(self.enums.items())},
            "artifact_mechanisms": sorted(self.mechanisms),
            "has_other_tool_use": self.other_tool_use,
            "unrecognized_tool_payload": self.unrecognized_payload,
        }


def _typename(v) -> str:
    if v is None:
        return "null"
    return {bool: "bool", int: "int", float: "float", str: "str", list: "list", dict: "dict"}.get(
        type(v), type(v).__name__
    )


# Known export JSON basenames/dirs eligible for schema enum extraction (never arbitrary user files).
_KNOWN_ENUM_JSON_FILES = frozenset(
    {
        "conversations.json",
        "projects.json",
        "message_feedback.json",
        "group_chats.json",
        "shared_conversations.json",
        "memories.json",
        "user_settings.json",
        "user.json",
        "users.json",
        "library_files.json",
        "export_manifest.json",
    }
)


def _enum_root_for(archive_path: str) -> str | None:
    """Return canonical export JSON file kind eligible for enum extraction, or None."""
    base = archive_path.rsplit("/", 1)[-1].lower()
    if base == "conversations.json" or (
        base.startswith("conversations-") and base.endswith(".json")
    ):
        return "conversations"
    if base in _KNOWN_ENUM_JSON_FILES:
        return base[:-5]
    norm = f"/{archive_path.lower()}"
    if "/design_chats/" in norm and base.endswith(".json"):
        return "design_chats"
    if "/projects/" in norm and base.endswith(".json"):
        return "projects"
    return None


def _is_known_export_json(archive_path: str) -> bool:
    return _enum_root_for(archive_path) is not None


_MAPPING_NODE_RE = re.compile(r"^conversations\[\]\.mapping\.[^.]+(?=\.|$)")
_ROOT_SEG_RE = re.compile(r"^[^.\[]+")

# Exact normalized parent JSON paths eligible for schema enum recording (NO suffix matching).
_ALLOWED_ENUM_PATHS: dict[str, frozenset[str]] = {
    "content_type": frozenset(
        {
            "conversations[].mapping.{*}.message.content",
            "conversations[].mapping.{*}.message.content.parts[]",
            "conversations[].mapping.{*}.message.content.parts[].audio_asset_pointer",
        }
    ),
    "type": frozenset(
        {
            "conversations[].chat_messages[].content[]",
            "design_chats.messages[].content.contentBlocks[]",
        }
    ),
    "role": frozenset(
        {
            "conversations[].mapping.{*}.message.author",
            "group_chats.chats[].messages[]",
            "design_chats.messages[]",
            "design_chats.messages[].content",
        }
    ),
    "sender": frozenset({"conversations[].chat_messages[]"}),
    "rating": frozenset({"message_feedback[]"}),
    "model_slug": frozenset({"conversations[].mapping.{*}.message.metadata"}),
    "default_model_slug": frozenset({"conversations[]"}),
    "mime_type": frozenset(
        {
            "conversations[].mapping.{*}.message.metadata.attachments[]",
            "library_files[]",
        }
    ),
    "mimeType": frozenset(
        {
            "conversations[].mapping.{*}.message.metadata.attachments[]",
            "library_files[]",
        }
    ),
    "file_type": frozenset({"conversations[].chat_messages[].attachments[]"}),
    "language": frozenset({"conversations[].mapping.{*}.message.content"}),
}


def _is_allowed_enum_path(field: str, parent_path: str, enum_root: str | None = None) -> bool:
    """Restrict enum value recording to exact known export schema paths (never user dicts)."""
    allowed = _ALLOWED_ENUM_PATHS.get(field)
    if not allowed:
        return False
    norm = (
        _ROOT_SEG_RE.sub(enum_root, parent_path, count=1) if enum_root is not None else parent_path
    )
    norm = _MAPPING_NODE_RE.sub("conversations[].mapping.{*}", norm)
    return norm in allowed


def _walk(
    obj,
    path: str,
    fp: _FP,
    depth: int = 0,
    *,
    collect_enums: bool = True,
    enum_root: str | None = None,
) -> None:
    if depth > _MAX_DEPTH:
        return
    if isinstance(obj, dict):
        btype = obj.get("type")
        # artifact-mechanism bucketing for tool_use blocks
        if btype == "tool_use":
            name = obj.get("name") or ""
            base = name.split(":")[-1].lower()
            if base in ARTIFACT_MECHANISMS or "show_widget" in base or "widget" in base:
                fp.mechanisms.add("show_widget" if "widget" in base else base)
            else:
                fp.other_tool_use = True
                inp = obj.get("input") or {}
                if isinstance(inp, dict) and any(
                    isinstance(inp.get(k), str) and len(inp[k]) >= _PAYLOAD_MIN
                    for k in _PAYLOAD_KEYS
                ):
                    fp.unrecognized_payload = True
        if btype in ("tool_use", "tool_result", "tool_call"):
            for k, v in obj.items():
                child = f"{path}.{k}" if path else k
                fp.paths[child].add(_typename(v))
            sv = _safe_enum(btype)
            if collect_enums and sv and _is_allowed_enum_path("type", path, enum_root):
                fp.enums["type"].add(sv)
            return
        parent_key = path.rsplit(".", 1)[-1].replace("[]", "") if path else ""
        collapse_children = parent_key in _DYNAMIC_MAP_KEYS
        for k, v in obj.items():
            seg = "{*}" if (collapse_children or _is_id_key(str(k))) else k
            child = f"{path}.{seg}" if path else seg
            fp.paths[child].add(_typename(v))
            if collect_enums and k in ENUM_FIELDS and _is_allowed_enum_path(k, path, enum_root):
                sv = _safe_enum(v)
                if sv is not None:
                    fp.enums[k].add(sv)
            if k in OPAQUE_KEYS:
                continue
            _walk(v, child, fp, depth + 1, collect_enums=collect_enums, enum_root=enum_root)
    elif isinstance(obj, list):
        child = f"{path}[]"
        for item in obj:
            fp.paths[child].add(_typename(item))
            _walk(item, child, fp, depth + 1, collect_enums=collect_enums, enum_root=enum_root)


def _root_for(name: str) -> str:
    """Logical root path for a file: prefer its parent dir (projects, design_chats),
    else the normalized stem (shard digits stripped, ids collapsed)."""
    parts = [p for p in name.split("/") if p]
    parent = parts[-2] if len(parts) >= 2 else ""
    if parent and not _is_id_key(parent) and not _UUID_RE.search(parent):
        return _pattern(parent)
    stem = parts[-1].rsplit(".", 1)[0]
    s = _pattern(stem)
    s = re.sub(r"-?n+$", "", s)  # conversations-n -> conversations
    return s or "root"


def fingerprint_archive(ar: Archive) -> dict:
    fp = _FP()
    for n in ar.names():
        base = n.rsplit("/", 1)[-1]
        if base.lower() in _JUNK or base.startswith("._") or "/__MACOSX/" in f"/{n}":
            continue
        fp.files.add(_pattern(base))
        if "/" in n:
            d = n.rsplit("/", 1)[0].rsplit("/", 1)[-1]
            if not _is_id_key(d) and not _UUID_RE.search(d):
                fp.dirs.add(_pattern(d))
    # walk every JSON file structurally using streaming array iteration so 1GB+ shards
    # never load completely into RAM when ijson is installed.
    for n in ar.names():
        if not n.endswith(".json"):
            continue
        root = _root_for(n)
        enum_root = _enum_root_for(n)
        allow_enums = enum_root is not None
        try:
            first = ar._first_non_ws_byte(n)
            if first == b"[":
                child = f"{root}[]"
                for item in ar.iter_json_array(n):
                    fp.paths[child].add(_typename(item))
                    _walk(item, child, fp, 1, collect_enums=allow_enums, enum_root=enum_root)
            else:
                data = ar.read_json(n)
                _walk(data, root, fp, collect_enums=allow_enums, enum_root=enum_root)
        except Exception:  # noqa: BLE001
            continue
    return fp.to_dict()


def fingerprint_path(path) -> dict:
    with Archive(path) as ar:
        return fingerprint_archive(ar)


# -- union + diff -----------------------------------------------------
def union(fps: list[dict]) -> dict:
    files: set[str] = set()
    dirs: set[str] = set()
    mechanisms: set[str] = set()
    paths: dict[str, set[str]] = defaultdict(set)
    enums: dict[str, set[str]] = defaultdict(set)
    other_tool_use = False
    unrecognized = False
    for fp in fps:
        files.update(fp.get("files", []))
        dirs.update(fp.get("dirs", []))
        mechanisms.update(fp.get("artifact_mechanisms", []))
        other_tool_use |= fp.get("has_other_tool_use", False)
        unrecognized |= fp.get("unrecognized_tool_payload", False)
        for k, v in fp.get("paths", {}).items():
            paths[k].update(v)
        for k, v in fp.get("enums", {}).items():
            enums[k].update(v)
    return {
        "files": sorted(files),
        "dirs": sorted(dirs),
        "paths": {k: sorted(v) for k, v in sorted(paths.items())},
        "enums": {k: sorted(v) for k, v in sorted(enums.items())},
        "artifact_mechanisms": sorted(mechanisms),
        "has_other_tool_use": other_tool_use,
        "unrecognized_tool_payload": unrecognized,
    }


# the meaningful, privacy-safe, fully-coverable drift dimensions (paths are reference-only
# — deep third-party metadata leaves are noise we don't parse, so not a hard gate)
MEANINGFUL_DIMS = ("files", "dirs", "enums", "artifact_mechanisms")


def covers(superset: dict, subset: dict, dims=MEANINGFUL_DIMS) -> list[str]:
    """Return items in `subset` missing from `superset` across `dims` (empty == covers)."""
    missing: list[str] = []
    if "files" in dims:
        for f in subset.get("files", []):
            if f not in superset.get("files", []):
                missing.append(f"file:{f}")
    if "dirs" in dims:
        for d in subset.get("dirs", []):
            if d not in superset.get("dirs", []):
                missing.append(f"dir:{d}")
    if "enums" in dims:
        for field, values in subset.get("enums", {}).items():
            have = set(superset.get("enums", {}).get(field, []))
            for v in values:
                if v not in have:
                    missing.append(f"enum:{field}={v}")
    if "artifact_mechanisms" in dims:
        for m in subset.get("artifact_mechanisms", []):
            if m not in superset.get("artifact_mechanisms", []):
                missing.append(f"mechanism:{m}")
    if "paths" in dims:
        for path, types in subset.get("paths", {}).items():
            have = set(superset.get("paths", {}).get(path, []))
            for t in types:
                if t not in have:
                    missing.append(f"path:{path}={t}")
    return missing


def diff(baseline: dict, current: dict, dims=MEANINGFUL_DIMS) -> dict:
    """Drift report: what `current` adds / removes vs the baseline (over `dims`)."""
    return {
        "added": covers(baseline, current, dims),  # in current, not baseline => new/drift
        "removed": covers(current, baseline, dims),  # in baseline, not current => disappeared
    }


def check_format(export_path, source: str | None = None) -> dict:
    """Fingerprint an export and diff it against the packaged per-format baseline."""
    base_all = load_baseline()
    if source is None:
        from .parsers.registry import detect_parser

        source = detect_parser(export_path).source
    base = base_all.get(source, {})
    cur = fingerprint_path(export_path)
    report = diff(base, cur)  # meaningful-dimension drift (the gate)
    report["source"] = source
    report["path_added"] = covers(base, cur, dims=("paths",))  # informational only
    report["path_removed"] = covers(cur, base, dims=("paths",))
    return report


# -- privacy gate -----------------------------------------------------
def leak_scan(fp: dict) -> list[str]:
    """Return offending strings if any value smells like content/PII. Empty == clean."""
    bad: list[str] = []

    def check(s: str, where: str):
        if _EMAIL_RE.search(s):
            bad.append(f"email-like @ {where}: {s[:40]}")
        if _UUID_RE.search(s):
            bad.append(f"uuid-like @ {where}: {s[:40]}")
        if _URL_RE.search(s):
            bad.append(f"url-like @ {where}: {s[:40]}")
        if len(s) > 60:
            bad.append(f"too-long @ {where}: {s[:40]}…")

    for field, values in fp.get("enums", {}).items():
        for v in values:
            check(v, f"enum:{field}")
    for f in fp.get("files", []) + fp.get("dirs", []):
        check(f, "file/dir")
    for path in fp.get("paths", {}):  # defense: path keys must be format-defined, never ids
        if _EMAIL_RE.search(path) or _UUID_RE.search(path) or _URL_RE.search(path):
            bad.append(f"sensitive-path @ path-key: {path[:60]}")
        for seg in path.replace("[]", "").split("."):
            if seg and seg != "{*}":
                check(seg, "path-key")
    return bad
