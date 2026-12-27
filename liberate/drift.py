"""Truly zero-PII schema drift reporting and friendly GitHub issue prompt.

CLOSED PUBLIC SCHEMA GUARANTEE:
``meta/drift_report.json`` NEVER emits arbitrary archive filenames (``file:*``), user
directory names (``dir:*``), conversation text, titles, emails, phone numbers, UUIDs, or
unrestricted strings. It emits ONLY:
- Strictly validated lowercase format-constant enum tokens (``[a-z0-9_.-]+``) for known
  schema fields (``block.type``, ``content_type``, ``artifact_mechanisms``, known enum diffs)
- Extension counts (e.g. ``{".pdf": 2}``) for unexpected non-JSON archive files
- Numeric counts of gracefully skipped malformed records/shards
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __version__
from .archive import Archive
from .fingerprint import check_format
from .parsers.base import NormalizedConversation
from .util import sanitize_error_text

ISSUE_URL = "https://github.com/penfieldlabs/penfield-liberate/issues/new"

_UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{6,}", re.I)
_EMAIL_RE = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")
_PHONE_RE = re.compile(r"(?:\+?\d[\d\s().-]{8,}\d)")
_MAX_MODEL_SLUG_LEN = 32
_MODEL_SLUG_RE = re.compile(
    r"^(?:"
    r"gpt-\d+(?:-\d+)*(?:o)?"
    r"(?:-(?:mini|nano|turbo|preview|thinking|pro|browsing|dalle|gizmo|mobile|t-mini))*"
    r"|o[1-9](?:-(?:mini|preview|pro|high|low|medium))*"
    r"|claude-(?:\d+(?:[.-]\d+)*|opus|sonnet|haiku)(?:-(?:\d+(?:[.-]\d+)*|opus|sonnet|haiku|latest))*"
    r"|text-davinci-\d{3}(?:-render-(?:sha|paid))?"
    r"|auto|research"
    r")$"
)
_SAFE_DRIFT_RE = re.compile(
    r"^FORMAT_DRIFT\s+(block\.type|content_type)=['\"]?([^'\"]{1,80})['\"]?$"
)
_MEMORY_DRIFT_RE = re.compile(
    r"^FORMAT_DRIFT\s+memories\.(conversations_memory|project_memory|project_memories|entry)=(dict|list|int|float|bool|str)$"
)
_ALLOWLISTED_STRUCTURAL_TOKENS = frozenset(
    {
        "text",
        "multimodal_text",
        "thoughts",
        "reasoning_recap",
        "code",
        "execution_output",
        "tether_browsing_display",
        "tether_quote",
        "sonic_webpage",
        "system_error",
        "user_editable_context",
        "model_editable_context",
        "app_pairs",
        "computer_output",
        "super_widget",
        "audio_asset_pointer",
        "audio_transcription",
        "image_asset_pointer",
        "real_time_user_audio_video_asset_pointer",
        "tool_use",
        "tool_call",
        "tool_result",
        "thinking",
        "token_budget",
        "flag",
        "document",
        "image",
        "injected_prompt_block",
        "user",
        "assistant",
        "human",
        "system",
        "tool",
        "thumbs_up",
        "thumbs_down",
        "create_file",
        "make_file",
        "write_file",
        "str_replace",
        "edit_file",
        "artifacts",
        "artifact",
        "make_artifact",
        "show_widget",
    }
)
_KNOWN_ENUM_PREFIXES = (
    "enum:content_type=",
    "enum:type=",
    "enum:role=",
    "enum:sender=",
    "enum:rating=",
    "enum:model_slug=",
    "enum:default_model_slug=",
    "mechanism:",
)


_HANDLED_BY_PARSER: dict[str, frozenset[str]] = {
    "chatgpt": frozenset(
        {
            "enum:content_type=text",
            "enum:content_type=multimodal_text",
            "enum:content_type=thoughts",
            "enum:content_type=reasoning_recap",
            "enum:content_type=code",
            "enum:content_type=execution_output",
            "enum:content_type=tether_browsing_display",
            "enum:content_type=tether_quote",
            "enum:content_type=sonic_webpage",
            "enum:content_type=system_error",
            "enum:content_type=user_editable_context",
            "enum:content_type=model_editable_context",
            "enum:content_type=app_pairs",
            "enum:content_type=computer_output",
            "enum:content_type=super_widget",
            "enum:content_type=audio_asset_pointer",
            "enum:content_type=audio_transcription",
            "enum:content_type=image_asset_pointer",
            "enum:content_type=real_time_user_audio_video_asset_pointer",
            "enum:role=user",
            "enum:role=assistant",
            "enum:role=system",
            "enum:role=tool",
        }
    ),
    "claude": frozenset(
        {
            "enum:type=text",
            "enum:type=thinking",
            "enum:type=tool_use",
            "enum:type=tool_call",
            "enum:type=tool_result",
            "enum:type=token_budget",
            "enum:type=flag",
            "enum:type=document",
            "enum:type=image",
            "enum:type=injected_prompt_block",
            "enum:sender=human",
            "enum:sender=assistant",
            "enum:role=user",
            "enum:role=assistant",
        }
    ),
}
_CANVAS_SKIP_WARNING_KEYS = frozenset(
    {
        "canvas_update_skipped_unsafe_pattern",
        "canvas_update_skipped_size_limit",
        "canvas_update_unresolved_target",
        "canvas_update_malformed_payload",
        "canvas_update_invalid_entry",
        "canvas_update_truncated_batch",
        "canvas_create_truncated_size_limit",
        "canvas_create_malformed_payload",
    }
)


@dataclass
class DriftSummary:
    source: str
    unknown_block_types: list[str] = field(default_factory=list)
    unknown_content_types: list[str] = field(default_factory=list)
    baseline_added: list[str] = field(default_factory=list)
    unknown_extension_counts: dict[str, int] = field(default_factory=dict)
    unparseable_records: int = 0
    unparseable_shards: int = 0
    canvas_updates_skipped: int = 0
    warning_counts: dict[str, int] = field(default_factory=dict)
    report_path: Path | None = None

    @property
    def has_drift(self) -> bool:
        return bool(
            self.unknown_block_types
            or self.unknown_content_types
            or self.baseline_added
            or self.unparseable_records
            or self.unparseable_shards
            or self.warning_counts
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.1",
            "generator": "penfield-liberate",
            "generator_version": __version__,
            "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "privacy_guarantee": (
                "Closed schema: format-constant enum tokens, extension counts, and record counts "
                "ONLY. Zero user text, titles, filenames, directories, emails, or UUIDs."
            ),
            "source": self.source,
            "has_drift": self.has_drift,
            "unknown_block_types": sorted(self.unknown_block_types),
            "unknown_content_types": sorted(self.unknown_content_types),
            "baseline_added": sorted(self.baseline_added),
            "unknown_extension_counts": dict(sorted(self.unknown_extension_counts.items())),
            "unparseable_records": self.unparseable_records,
            "unparseable_shards": self.unparseable_shards,
            "canvas_updates_skipped": self.canvas_updates_skipped,
            "warning_counts": dict(sorted(self.warning_counts.items())),
            "issue_url": ISSUE_URL,
        }


def _is_safe_model_slug(low: str) -> bool:
    """Strict vendor+version check with PII/secret guard for model slugs only."""
    if not low or len(low) > _MAX_MODEL_SLUG_LEN:
        return False
    if not _MODEL_SLUG_RE.match(low):
        return False
    if _UUID_RE.search(low) or _EMAIL_RE.search(low) or _PHONE_RE.search(low):
        return False
    return sanitize_error_text(low) == low


def _anonymized_token(raw_val: str, *, allow_model_slug: bool = False) -> str:
    """Return an allowlisted structural constant or a non-reversible anonymized hash."""
    low = raw_val.strip().lower()
    if low in _ALLOWLISTED_STRUCTURAL_TOKENS:
        return low
    if allow_model_slug and _is_safe_model_slug(low):
        return low
    digest = hashlib.sha256(low.encode("utf-8", errors="ignore")).hexdigest()[:10]
    return f"hash:{digest}"


def _sanitize_baseline_added_item(item: str) -> str | None:
    """Only admit allowlisted schema constants or anonymized hashes — NEVER PII or filenames."""
    for prefix in _KNOWN_ENUM_PREFIXES:
        if item.startswith(prefix):
            val = item[len(prefix) :]
            is_model_field = prefix in ("enum:model_slug=", "enum:default_model_slug=")
            safe_val = _anonymized_token(val, allow_model_slug=is_model_field)
            return f"{prefix}{safe_val}"
    return None


def _sanitize_warning(warning: str) -> tuple[str, str | None, str | None]:
    """Classify a parser warning into a zero-PII category + allowlisted/hashed token."""
    w = (warning or "").strip()
    mm = _MEMORY_DRIFT_RE.match(w)
    if mm:
        return f"memories_schema_drift:{mm.group(1)}:{mm.group(2)}", None, None
    m = _SAFE_DRIFT_RE.match(w)
    if m:
        kind, raw_tok = m.group(1), m.group(2)
        safe_tok = _anonymized_token(raw_tok)
        if kind == "block.type":
            return f"unknown_block_type:{safe_tok}", safe_tok, None
        return f"unknown_content_type:{safe_tok}", None, safe_tok
    wl = w.lower()
    if "str_replace before create_file" in wl:
        return "str_replace_before_create_file", None, None
    if "canvas_update_skipped_unsafe_pattern" in wl:
        return "canvas_update_skipped_unsafe_pattern", None, None
    if "canvas_update_skipped_size_limit" in wl:
        return "canvas_update_skipped_size_limit", None, None
    if "canvas_update_unresolved_target" in wl:
        return "canvas_update_unresolved_target", None, None
    if "canvas_update_malformed_payload" in wl:
        return "canvas_update_malformed_payload", None, None
    if "canvas_update_invalid_entry" in wl:
        return "canvas_update_invalid_entry", None, None
    if "canvas_update_truncated_batch" in wl:
        return "canvas_update_truncated_batch", None, None
    if "canvas_create_truncated_size_limit" in wl:
        return "canvas_create_truncated_size_limit", None, None
    if "canvas_create_malformed_payload" in wl:
        return "canvas_create_malformed_payload", None, None
    if "shard parse error" in wl:
        return "unparseable_shard", None, None
    if "record parse error" in wl:
        return "unparseable_record", None, None
    if "parse error" in wl:
        return "unparseable_file", None, None
    return "other_parser_warning", None, None


def collect_drift(
    conversations: list[NormalizedConversation],
    *,
    export_path: Path | None = None,
    source: str | None = None,
) -> DriftSummary:
    """Build a strictly zero-PII :class:`DriftSummary` from parsed conversations + baseline diff."""
    detected_source = source or (conversations[0].source if conversations else "unknown")
    summary = DriftSummary(source=detected_source)

    block_types: set[str] = set()
    content_types: set[str] = set()
    counts: Counter[str] = Counter()

    for conv in conversations:
        for raw_w in conv.metadata.get("parse_warnings") or []:
            cat, btype, ctype = _sanitize_warning(str(raw_w))
            counts[cat] += 1
            if btype:
                block_types.add(btype)
            if ctype:
                content_types.add(ctype)
            if cat == "unparseable_record":
                summary.unparseable_records += 1
            elif cat in ("unparseable_shard", "unparseable_file"):
                summary.unparseable_shards += 1
            elif cat in _CANVAS_SKIP_WARNING_KEYS:
                summary.canvas_updates_skipped += 1

    if export_path is not None and export_path.exists():
        try:
            fp_report = check_format(export_path, detected_source)
            handled_tokens = _HANDLED_BY_PARSER.get(detected_source, frozenset())
            safe_added: list[str] = []
            for item in fp_report.get("added", []):
                raw_item = str(item)
                # Parsers handle arbitrary model slugs generically; new model names are
                # never structural schema drift.
                if raw_item.startswith(("enum:model_slug=", "enum:default_model_slug=")):
                    continue
                cleaned = _sanitize_baseline_added_item(raw_item)
                if cleaned and cleaned not in handled_tokens:
                    safe_added.append(cleaned)
            summary.baseline_added = sorted(set(safe_added))

            # Record ONLY file extension counts for non-JSON archive members (zero filenames).
            ext_counts: Counter[str] = Counter()
            with Archive(export_path) as ar:
                for name in ar.names():
                    ext = Path(name.rsplit("/", 1)[-1]).suffix.lower()
                    if ext and ext != ".json" and re.fullmatch(r"\.[a-z0-9]{1,10}", ext):
                        ext_counts[ext] += 1
            summary.unknown_extension_counts = dict(sorted(ext_counts.items()))
        except Exception:  # noqa: BLE001 - drift check is always best-effort
            pass

    summary.unknown_block_types = sorted(block_types)
    summary.unknown_content_types = sorted(content_types)
    summary.warning_counts = dict(sorted(counts.items()))
    return summary


def write_drift_report(summary: DriftSummary, meta_dir: Path) -> Path:
    """Write ``meta/drift_report.json`` atomically and record its path on *summary*."""
    from .util import atomic_write_text, ensure_private_dir

    out_dir = Path(meta_dir)
    ensure_private_dir(out_dir)
    path = out_dir / "drift_report.json"
    payload = summary.to_dict()
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")
    summary.report_path = path
    return path


def format_drift_notice(summary: DriftSummary) -> str:
    """Format a friendly console notice encouraging users to report novel schema drift."""
    parts: list[str] = []
    if summary.unknown_block_types:
        parts.append(f"new block types: {', '.join(summary.unknown_block_types)}")
    if summary.unknown_content_types:
        parts.append(f"new content types: {', '.join(summary.unknown_content_types)}")
    if summary.baseline_added:
        preview = ", ".join(summary.baseline_added[:5])
        more = (
            f" (+{len(summary.baseline_added) - 5} more)" if len(summary.baseline_added) > 5 else ""
        )
        parts.append(f"new schema tokens: {preview}{more}")
    if summary.unparseable_records:
        parts.append(f"{summary.unparseable_records} malformed record(s) skipped gracefully")
    if summary.unparseable_shards:
        parts.append(f"{summary.unparseable_shards} unreadable file(s) skipped gracefully")
    if summary.canvas_updates_skipped:
        parts.append(f"{summary.canvas_updates_skipped} Canvas update(s) skipped/truncated")

    detail = "; ".join(parts) or "schema differences observed"
    if summary.report_path is not None:
        report_line = (
            "  A zero-PII schema report (schema tokens & counts ONLY, no filenames or user text) "
            f"was saved to:\n    {summary.report_path}\n"
        )
    else:
        report_line = (
            "  Dry-run mode: no meta/drift_report.json file was written (re-run without "
            "--dry-run to save a zero-PII schema report).\n"
        )
    return (
        f"\nNotice: Novel {summary.source} export schema drift detected ({detail}).\n"
        f"  Your export still completed best-effort with no run aborted.\n"
        f"{report_line}"
        f"  Help keep open-source liberation up to date — please open an issue and paste it:\n"
        f"    {ISSUE_URL}\n"
    )
