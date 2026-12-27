"""Vault writer: dual-write Obsidian (obsidian-wikilink-types) + Penfield Markdown/YAML.

Every note carries:
- Valid writable Penfield ``type:`` (never decision/entity/project/identity_core/etc.)
- Richer human/Obsidian ``note_type:``
- Stable ``id:`` in frontmatter + human-readable collision-free filename slug
- Normalized ``tags:`` capped at <= 10
- Identical outgoing relationships in BOTH YAML frontmatter AND markerless ``## Relationships``
- Preserves user/agent-edited bodies, titles, tags, custom frontmatter, and relationships
  when resuming an interrupted job.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..parsers.base import AttachmentRef, EmbeddedArtifact, NormalizedConversation
from ..schema import (
    VALID_REL_TYPES,
    SlugRegistry,
    markdown_code_fence,
    normalize_tags,
    penfield_type_for,
)
from ..util import atomic_write_text, ensure_private_dir
from ..vault_io import (
    VaultNote,
    _code_fence_line_mask,
    _scan_code_fences,
    escape_liberate_markers,
    is_dnr_flagged,
    normalize_relationships,
    read_vault,
    render_alternate_branches_section,
    render_note,
    strip_relationships_section,
    write_text_if_changed,
)
from .report import write_vault_reports

# kind -> (note_type, vault subdirectory)
_KIND_MAP: dict[str, tuple[str, str]] = {
    "conversation": ("conversation", "conversations"),
    "custom_instructions": ("custom_instructions", "custom-instructions"),
    "native_memory": ("native_memory", "claude-memories"),
    "project": ("project", "projects"),
    "project_doc": ("project_doc", "projects"),
}

_EXTRACTED_DIRS: dict[str, str] = {
    "decision": "decisions",
    "conversation": "decisions",
    "fact": "facts",
    "preference": "preferences",
    "insight": "insights",
    "correction": "corrections",
    "strategy": "strategies",
    "task": "tasks",
}

_STANDARD_FM_KEYS: frozenset[str] = frozenset(
    {
        "id",
        "type",
        "note_type",
        "title",
        "source",
        "created",
        "updated",
        "model",
        "messages",
        "importance",
        "confidence",
        "entity_type",
        "conversations",
        "project",
        "project_uuid",
        "source_conversation",
        "source_conversations",
        "source_conversation_id",
        "source_conversation_ids",
        "artifact_tool",
        "liberate_body_sha256",
        "liberate_rel_sha256",
        "liberate_alt_branches_sha256",
        "omitted_branches",
        "omitted_branch_messages",
        "alternate_branches",
        "alternate_branch_messages",
        "is_placeholder_stub",
        "do_not_remember",
        "shared",
        "tags",
    }
)

_PRESERVED_STANDARD_FIELDS: tuple[str, ...] = (
    "title",
    "note_type",
    "importance",
    "confidence",
    "tags",
    "do_not_remember",
    "source_conversation",
    "source_conversations",
    "source_conversation_id",
    "source_conversation_ids",
    "created",
    "updated",
    "entity_type",
    "project",
    "project_uuid",
    "model",
    "messages",
    "shared",
)

_DELETABLE_MANAGED_FIELDS: tuple[str, ...] = (
    "project",
    "project_uuid",
    "confidence",
    "created",
    "updated",
    "model",
    "messages",
    "entity_type",
    "source_conversation",
    "do_not_remember",
    "shared",
)

_OBSIDIAN_WIKILINK_TYPES_CONFIG = {
    "relationshipTypes": [
        {"key": "supersedes", "label": "Supersedes", "description": "Replaces outdated knowledge"},
        {
            "key": "contradicts",
            "label": "Contradicts",
            "description": "Challenges an existing claim",
        },
        {"key": "supports", "label": "Supports", "description": "Provides evidence for a claim"},
        {"key": "causes", "label": "Causes", "description": "Leads to or produces another"},
        {"key": "influenced_by", "label": "Influenced By", "description": "Shaped by a factor"},
        {"key": "parent_of", "label": "Parent Of", "description": "Broader topic containing other"},
        {"key": "child_of", "label": "Child Of", "description": "Subset of a broader topic"},
        {"key": "sibling_of", "label": "Sibling Of", "description": "Peer under same parent"},
        {"key": "updates", "label": "Updates", "description": "Modifies or refines knowledge"},
        {
            "key": "evolution_of",
            "label": "Evolution Of",
            "description": "Develops from earlier idea",
        },
        {"key": "prerequisite_for", "label": "Prerequisite For", "description": "Required before"},
        {"key": "implements", "label": "Implements", "description": "Concrete realization"},
        {"key": "documents", "label": "Documents", "description": "Describes a system or chat"},
        {"key": "example_of", "label": "Example Of", "description": "Instance of a pattern"},
        {"key": "tests", "label": "Tests", "description": "Validates an implementation"},
        {"key": "responds_to", "label": "Responds To", "description": "Answers a previous note"},
        {"key": "references", "label": "References", "description": "Cites source material"},
        {"key": "inspired_by", "label": "Inspired By", "description": "Motivated by earlier work"},
        {"key": "follows", "label": "Follows", "description": "Comes after in a process"},
        {"key": "precedes", "label": "Precedes", "description": "Comes before in a process"},
        {"key": "depends_on", "label": "Depends On", "description": "Requires a prerequisite"},
        {"key": "composed_of", "label": "Composed Of", "description": "Contains component parts"},
        {"key": "part_of", "label": "Part Of", "description": "Belongs to a larger whole"},
        {"key": "disputes", "label": "Disputes", "description": "Questions reasoning of another"},
    ]
}


@dataclass
class VaultStats:
    files_written: int = 0
    preserved_edited: int = 0
    by_type: dict[str, int] = field(default_factory=dict)
    by_note_type: dict[str, int] = field(default_factory=dict)
    artifacts_written: int = 0
    relationships_written: int = 0
    skipped: int = 0
    media_refs: int = 0
    written_ids: set[str] = field(default_factory=set)
    written_paths: set[str] = field(default_factory=set)
    allocated_slugs: dict[str, str] = field(default_factory=dict)
    allocated_items: list[tuple[NormalizedConversation, float, str, str]] = field(
        default_factory=list
    )


def _note_digest(fm: Mapping[str, Any], body: str, *, strip_rel: bool = True) -> str:
    """Hash generated body AND all managed standard frontmatter fields."""
    if strip_rel:
        rel_sha = fm.get("liberate_rel_sha256")
        clean_body = strip_relationships_section(
            body, expected_rel_sha=rel_sha if isinstance(rel_sha, str) else None
        ).strip()
    else:
        clean_body = body.strip()
    sig_fm: dict[str, Any] = {}
    for key in _PRESERVED_STANDARD_FIELDS:
        if key == "tags":
            sig_fm[key] = list(fm.get("tags") or [])
        elif key in fm and fm[key] is not None and fm[key] != "":
            sig_fm[key] = fm[key]
    payload = (
        json.dumps(sig_fm, sort_keys=True, ensure_ascii=False, default=str)
        + "\n\x00\n"
        + clean_body
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _note_was_user_edited(existing: VaultNote) -> bool:
    """Return True if an existing note's body OR standard frontmatter was edited."""
    recorded = existing.frontmatter.get("liberate_body_sha256")
    if not isinstance(recorded, str) or not recorded.strip():
        rel_sha = existing.frontmatter.get("liberate_rel_sha256")
        return bool(
            strip_relationships_section(
                existing.body,
                expected_rel_sha=rel_sha if isinstance(rel_sha, str) else None,
            ).strip()
        )
    return _note_digest(existing.frontmatter, existing.body) != recorded.strip()


def _merge_existing_note_preservations(
    fm: dict[str, Any],
    body: str,
    rels: dict[str, list[str]],
    existing: VaultNote | None,
) -> tuple[dict[str, Any], str, dict[str, list[str]], bool]:
    """Preserve existing user/agent edits, custom frontmatter, tags, and links on resume.

    Returns ``(merged_fm, final_body, merged_rels, was_preserved_edited)``.
    """
    existing_dnr = (
        existing is not None
        and not existing.parse_error
        and is_dnr_flagged(existing.frontmatter.get("do_not_remember"))
    )
    incoming_dnr = is_dnr_flagged(fm.get("do_not_remember"))
    monotonic_dnr = existing_dnr or incoming_dnr

    if existing is None or existing.parse_error:
        out_fm = dict(fm)
        if monotonic_dnr:
            out_fm["do_not_remember"] = True
        out_fm["liberate_body_sha256"] = _note_digest(out_fm, body, strip_rel=False)
        return out_fm, body, rels, False

    user_edited = _note_was_user_edited(existing)
    merged_fm = dict(fm)

    if "liberate_rel_sha256" in existing.frontmatter:
        merged_fm["liberate_rel_sha256"] = existing.frontmatter["liberate_rel_sha256"]

    for k, v in existing.frontmatter.items():
        ks = str(k)
        if (
            ks not in _STANDARD_FM_KEYS
            and ks.lower() not in VALID_REL_TYPES
            and ks not in merged_fm
        ):
            merged_fm[ks] = v

    raw_existing_tags = existing.frontmatter.get("tags")
    has_explicit_tags = "tags" in existing.frontmatter
    existing_tags = [str(t) for t in existing.tags if t]
    new_tags = [str(t) for t in (merged_fm.get("tags") or [])]
    if existing_tags:
        merged_fm["tags"] = normalize_tags(existing_tags + new_tags) or ["imported"]

    if user_edited:
        if existing.title:
            merged_fm["title"] = existing.title
        if has_explicit_tags:
            if isinstance(raw_existing_tags, list) and len(raw_existing_tags) == 0:
                merged_fm["tags"] = []
            elif existing_tags:
                merged_fm["tags"] = normalize_tags(existing_tags) or ["imported"]
        for field_key in _PRESERVED_STANDARD_FIELDS:
            if field_key in ("title", "tags"):
                continue
            if field_key in existing.frontmatter:
                merged_fm[field_key] = existing.frontmatter[field_key]
            elif field_key in _DELETABLE_MANAGED_FIELDS:
                merged_fm.pop(field_key, None)
        if "liberate_body_sha256" in existing.frontmatter:
            merged_fm["liberate_body_sha256"] = existing.frontmatter["liberate_body_sha256"]
        kept_rels: dict[str, list[str]] = {}
        for rtype, targets in existing.relationships.items():
            if rtype in VALID_REL_TYPES:
                kept_rels.setdefault(rtype, []).extend(targets)
        for rtype, targets in existing.inline_relationships.items():
            if rtype in VALID_REL_TYPES:
                kept_rels.setdefault(rtype, []).extend(targets)
        if monotonic_dnr:
            merged_fm["do_not_remember"] = True
        return merged_fm, existing.body, kept_rels, True

    if monotonic_dnr:
        merged_fm["do_not_remember"] = True

    merged_fm["liberate_body_sha256"] = _note_digest(merged_fm, body, strip_rel=False)
    merged_rels: dict[str, list[str]] = {k: list(v) for k, v in rels.items()}
    for rtype, targets in existing.relationships.items():
        if rtype in VALID_REL_TYPES:
            merged_rels.setdefault(rtype, []).extend(targets)
    return merged_fm, body, merged_rels, False


def _note_type_for_conv(conv: NormalizedConversation) -> str:
    if conv.kind == "conversation":
        if conv.metadata.get("design_chat"):
            return "design_chat"
        if conv.is_group_chat or conv.metadata.get("group_chat"):
            return "group_chat"
    return _KIND_MAP.get(conv.kind, ("reference", "other"))[0]


def _subdir_for_conv(conv: NormalizedConversation, out_dir: Path) -> Path:
    _, subdir = _KIND_MAP.get(conv.kind, ("reference", "other"))
    target_dir = out_dir / subdir
    if conv.kind == "conversation":
        target_dir = target_dir / conv.source
    return target_dir


def _frontmatter(
    conv: NormalizedConversation,
    note_type: str,
    importance: float,
    tag_prefix: str,
    *,
    stable_id: str | None = None,
) -> dict[str, Any]:
    raw_tags = ["imported", conv.source]
    if note_type == "design_chat":
        raw_tags.append("design-chat")
    if note_type == "group_chat":
        raw_tags.append("group-chat")
    if conv.metadata.get("has_reasoning"):
        raw_tags.append("reasoning")
    if conv.artifacts:
        raw_tags.append("has-artifacts")
    for t in conv.metadata.get("tags", []):
        raw_tags.append(str(t))

    fm: dict[str, Any] = {
        "id": stable_id or conv.id,
        "type": penfield_type_for(note_type),
        "note_type": note_type,
        "title": conv.title,
        "source": conv.source,
        "messages": conv.message_count,
        "importance": round(importance, 3),
        "tags": normalize_tags(raw_tags, prefix=tag_prefix) or ["imported"],
    }
    if conv.created_at:
        fm["created"] = conv.created_at
    if conv.updated_at:
        fm["updated"] = conv.updated_at
    if conv.model:
        fm["model"] = conv.model
    if conv.metadata.get("project"):
        fm["project"] = str(conv.metadata["project"])
    if conv.metadata.get("project_uuid"):
        fm["project_uuid"] = str(conv.metadata["project_uuid"])
    src_cid = conv.metadata.get("source_conversation_id")
    if isinstance(src_cid, str) and src_cid.strip():
        fm["source_conversation_id"] = src_cid.strip()
    src_cids = conv.metadata.get("source_conversation_ids")
    if isinstance(src_cids, list):
        clean_cids = [str(x).strip() for x in src_cids if isinstance(x, str) and x.strip()]
        if clean_cids:
            fm["source_conversation_ids"] = clean_cids
    if conv.do_not_remember:
        fm["do_not_remember"] = True
    if conv.metadata.get("shared"):
        fm["shared"] = True
    if conv.metadata.get("is_placeholder_stub"):
        fm["is_placeholder_stub"] = True
    if conv.alternate_branches:
        fm["alternate_branches"] = conv.omitted_branch_endpoints or len(conv.alternate_branches)
        fm["alternate_branch_messages"] = conv.omitted_branch_messages or sum(
            len(b.messages) for b in conv.alternate_branches
        )
    elif conv.omitted_branch_endpoints or conv.omitted_branch_messages:
        fm["omitted_branches"] = conv.omitted_branch_endpoints
        fm["omitted_branch_messages"] = conv.omitted_branch_messages
    return fm


_MD_REMOTE_IMAGE_RE = re.compile(
    r"!\[([^\]]*)\]\(\s*(<?https?://[^\s)>]+>?)(?:\s+[\"'][^\"']*[\"'])?\s*\)",
    re.IGNORECASE,
)
_HTML_TAG_NAME_RE = re.compile(r"^<([a-zA-Z][a-zA-Z0-9:-]*)\b", re.ASCII)
_HTML_IMG_SRC_RE = re.compile(
    r"\bsrc\s*=\s*(?:\"([^\"]*)\"|'([^']*)'|([^\s>]+))",
    re.IGNORECASE | re.DOTALL,
)
_HTML_ALT_RE = re.compile(
    r"\balt\s*=\s*(?:\"([^\"]*)\"|'([^']*)'|([^\s>]+))", re.IGNORECASE | re.DOTALL
)
_HTML_UNSAFE_TAG_NAMES: frozenset[str] = frozenset(
    {
        "img",
        "picture",
        "source",
        "iframe",
        "video",
        "audio",
        "embed",
        "object",
        "svg",
        "image",
        "link",
        "style",
        "script",
    }
)
_HTML_EXTERNAL_ATTR_RE = re.compile(
    r"(?:\b(?:style|srcset|background|poster)\s*=|=\s*(?:\"//|'//|//))",
    re.IGNORECASE,
)
_MD_REF_DEF_RE = re.compile(r"^[ ]{0,3}\[([^\]]+)\]:[ \t]*<?(\S+?)>?(?:\s|$)", re.MULTILINE)
_INLINE_CODE_SPAN_RE = re.compile(r"(?<!`)(`+)(?!`)(?:(?!\1)[^\n])+?\1(?!`)")
_UNESCAPED_WIKILINK_OPEN_RE = re.compile(r"(?<!\\)\[\[")
_MAX_HTML_TAG_SCAN = 2000
_MAX_MD_ALT_SCAN = 1000
_MAX_MD_URL_SCAN = 2048


def close_unclosed_fences(text: str) -> str:
    """Close any unclosed CommonMark fenced code block (`` ``` `` or ``~~~``) in *text*.

    Uses the shared ``_scan_code_fences`` state machine so list-scoped code blocks end cleanly
    when their enclosing list item ends (inserting an indented closing fence inside the list
    instead of a spurious column-0 fence at EOF), while properly closed blocks remain unchanged.
    """
    if not text or ("```" not in text and "~~~" not in text):
        return text
    has_trailing_nl = text.endswith("\n")
    lines = text[:-1].split("\n") if has_trailing_nl else text.split("\n")
    _, closers = _scan_code_fences(lines)
    if not closers:
        return text
    out = list(lines)
    for insert_idx, closer_line in reversed(closers):
        out.insert(insert_idx, closer_line)
    result = "\n".join(out)
    return f"{result}\n" if has_trailing_nl else result


def _norm_ref_label(label: str) -> str:
    return re.sub(r"\s+", " ", (label or "").strip()).casefold()


def _collect_md_ref_defs(text: str) -> dict[str, str]:
    """Collect normalized Markdown reference link definitions outside fenced code blocks."""
    defs: dict[str, str] = {}
    if "]:" not in text:
        return defs
    lines = text.split("\n")
    mask = _code_fence_line_mask(lines)
    prose_only = "\n".join(line for line, is_code in zip(lines, mask, strict=True) if not is_code)
    for m in _MD_REF_DEF_RE.finditer(prose_only):
        key = _norm_ref_label(m.group(1))
        dest = m.group(2).strip()
        if key and dest and key not in defs:
            defs[key] = dest
    return defs


def _format_ref_image_link(alt: str, dest: str) -> str:
    """Format a neutralized defined reference-style or shortcut Markdown image as a plain link."""
    label = f"Image: {alt}" if alt else "Image"
    low = dest.lower()
    if low.startswith(("http://", "https://", "//")):
        norm_url = f"https:{dest}" if low.startswith("//") else dest
        safe_url = norm_url.replace(" ", "%20")
        return f"[{label}]({safe_url})"
    return f"[{label}]"


def _neutralize_md_images(text: str, ref_defs: Mapping[str, str] | None = None) -> str:
    """Strictly linear O(n) neutralizer for inline and defined reference-style Markdown images.

    - Bounds alt-text scanning to ``_MAX_MD_ALT_SCAN`` (1000) chars and URL scanning to
      ``_MAX_MD_URL_SCAN`` (2048) chars; caches next ``]`` / ``)`` offsets so repeated ``![``
      runs in O(n). When either cap is hit without finding the closing delimiter, emits ``\\![``
      so the image cannot load.
    - Neutralizes reference-style ``![alt][ref]``, collapsed ``![alt][]``, and shortcut
      ``![label]`` (when not followed by ``(`` or ``[``) ONLY when the normalized label exists
      in *ref_defs*, leaving prose/code like ``great![1][2]``, ``vec![0; n][i]``, and
      ``if (![a][0])`` 100% untouched.
    """
    if "![" not in text:
        return text
    defs = ref_defs or {}
    out: list[str] = []
    i = 0
    n = len(text)
    next_rb = text.find("]", 0)
    next_rp = text.find(")", 0)
    while i < n:
        if text[i] == "!" and i + 1 < n and text[i + 1] == "[" and (i == 0 or text[i - 1] != "\\"):
            if next_rb != -1 and next_rb < i + 2:
                next_rb = text.find("]", i + 2)
            if next_rb == -1:
                out.append(text[i:])
                break
            if next_rb - (i + 2) > _MAX_MD_ALT_SCAN:
                out.append(r"\![")
                i += 2
                continue
            # Bounded balanced-bracket alt scan
            alt_limit = min(n, i + 2 + _MAX_MD_ALT_SCAN)
            depth = 1
            j = i + 2
            while j < alt_limit and depth > 0:
                ch = text[j]
                if ch == "\\" and j + 1 < alt_limit:
                    j += 2
                    continue
                if ch == "[":
                    depth += 1
                    if depth > 8:
                        break
                elif ch == "]":
                    depth -= 1
                j += 1
            if depth != 0:
                if alt_limit < n or depth > 8:
                    out.append(r"\![")
                    i += 2
                    continue
            else:
                alt = text[i + 2 : j - 1].strip()
                k = j
                # Case 1: Inline image `![alt](...)`
                if k < n and text[k] == "(":
                    url_limit = min(n, k + 1 + _MAX_MD_URL_SCAN)
                    if next_rp != -1 and next_rp < k + 1:
                        next_rp = text.find(")", k + 1)
                    if next_rp == -1 or next_rp >= url_limit:
                        if url_limit < n:
                            out.append(r"\![")
                            i += 2
                            continue
                    else:
                        m_pos = k + 1
                        while m_pos < url_limit and text[m_pos] in " \t":
                            m_pos += 1
                        url = ""
                        end_paren: int | None = None
                        p_depth = 1
                        if m_pos < url_limit and text[m_pos] == "<":
                            close_ang = text.find(">", m_pos + 1, url_limit)
                            if close_ang != -1:
                                url = text[m_pos + 1 : close_ang].strip()
                                close_p = text.find(")", close_ang + 1, url_limit)
                                if close_p != -1:
                                    end_paren = close_p
                                    p_depth = 0
                        else:
                            p_cur = m_pos
                            while p_cur < url_limit and p_depth > 0:
                                c = text[p_cur]
                                if c == "\\" and p_cur + 1 < url_limit:
                                    p_cur += 2
                                    continue
                                if c == "(":
                                    p_depth += 1
                                    if p_depth > 8:
                                        break
                                elif c == ")":
                                    p_depth -= 1
                                p_cur += 1
                            if p_depth == 0:
                                end_paren = p_cur - 1
                                inner_dest = text[m_pos:end_paren].strip()
                                url = inner_dest.split()[0] if inner_dest else ""
                        if end_paren is not None and url:
                            low_url = url.lower()
                            if low_url.startswith(("http://", "https://", "//")):
                                norm_url = f"https:{url}" if low_url.startswith("//") else url
                                safe_url = norm_url.replace(" ", "%20")
                                label = f"Image: {alt}" if alt else "Image"
                                out.append(f"[{label}]({safe_url})")
                                i = end_paren + 1
                                continue
                        elif end_paren is None and (url_limit < n or p_depth > 8):
                            out.append(r"\![")
                            i += 2
                            continue
                # Case 2: Reference-style image `![alt][ref]` or `![alt][]` (ONLY if defined!)
                if defs:
                    ref_pos = k
                    while ref_pos < n and text[ref_pos] in " \t":
                        ref_pos += 1
                    if ref_pos < n and text[ref_pos] == "[":
                        ref_limit = min(n, ref_pos + 1 + _MAX_MD_ALT_SCAN)
                        close_ref = text.find("]", ref_pos + 1, ref_limit)
                        if close_ref != -1 and "\n" not in text[ref_pos:close_ref]:
                            raw_ref = text[ref_pos + 1 : close_ref].strip()
                            ref_key = _norm_ref_label(raw_ref or alt)
                            if ref_key in defs:
                                out.append(_format_ref_image_link(alt, defs[ref_key]))
                                i = close_ref + 1
                                continue
                    # Case 3: Shortcut reference image `![label]` (NOT followed by `(` or `[`)
                    if alt and not (k < n and text[k] in "(["):
                        alt_key = _norm_ref_label(alt)
                        if alt_key in defs:
                            out.append(_format_ref_image_link(alt, defs[alt_key]))
                            i = j
                            continue
        out.append(text[i])
        i += 1
    return "".join(out)


def _neutralize_html_external_tags(text: str) -> str:
    """Strictly linear O(n) neutralizer for closed AND unclosed external-loading HTML tags."""
    if "<" not in text:
        return text
    out: list[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        lt = text.find("<", pos)
        if lt == -1:
            out.append(text[pos:])
            break
        if lt > pos:
            out.append(text[pos:lt])
        scan_end = min(n, lt + _MAX_HTML_TAG_SCAN + 1)
        gt = text.find(">", lt + 1, scan_end)
        next_lt = text.find("<", lt + 1, scan_end)
        is_closed = gt != -1 and (next_lt == -1 or gt < next_lt)
        if is_closed:
            seg_end = gt + 1
        elif next_lt != -1:
            seg_end = next_lt
        else:
            seg_end = scan_end
        chunk = text[lt:seg_end]

        m_name = _HTML_TAG_NAME_RE.match(chunk)
        if m_name is not None:
            tag_name = m_name.group(1).lower()
            has_ext_attr = bool(_HTML_EXTERNAL_ATTR_RE.search(chunk))
            if tag_name == "img" and is_closed and not has_ext_attr:
                src_m = _HTML_IMG_SRC_RE.search(chunk)
                url = (
                    (src_m.group(1) or src_m.group(2) or src_m.group(3) or "").strip()
                    if src_m
                    else ""
                )
                low = url.lower()
                if low.startswith(("http://", "https://", "//")):
                    norm_url = f"https:{url}" if low.startswith("//") else url
                    safe_url = norm_url.replace(" ", "%20")
                    alt_m = _HTML_ALT_RE.search(chunk)
                    alt = (
                        (alt_m.group(1) or alt_m.group(2) or alt_m.group(3) or "").strip()
                        if alt_m
                        else ""
                    )
                    label = f"Image: {alt}" if alt else "Image"
                    out.append(f"[{label}]({safe_url})")
                    pos = seg_end
                    continue
            if tag_name in _HTML_UNSAFE_TAG_NAMES or has_ext_attr:
                out.append("&lt;" + chunk[1:])
                pos = seg_end
                continue

        out.append(chunk)
        pos = seg_end
    return "".join(out)


def _neutralize_remote_images_prose(text: str, ref_defs: Mapping[str, str] | None = None) -> str:
    """Convert Markdown/HTML external embeds into plain links or escaped text (O(n), multiline)."""
    out = _neutralize_md_images(text, ref_defs=ref_defs)
    out = _neutralize_html_external_tags(out)
    return out


def _sanitize_prose_chunk(
    chunk: str,
    *,
    allow_remote_images: bool = False,
    ref_defs: Mapping[str, str] | None = None,
) -> str:
    """Transform a non-fenced prose block (preserving inline code spans and multiline HTML)."""
    if "`" not in chunk:
        seg = chunk
        if not allow_remote_images:
            seg = _neutralize_remote_images_prose(seg, ref_defs=ref_defs)
        return _UNESCAPED_WIKILINK_OPEN_RE.sub(r"\\[\\[", seg)
    parts: list[str] = []
    pos = 0
    for m in _INLINE_CODE_SPAN_RE.finditer(chunk):
        seg = chunk[pos : m.start()]
        if seg:
            if not allow_remote_images:
                seg = _neutralize_remote_images_prose(seg, ref_defs=ref_defs)
            seg = _UNESCAPED_WIKILINK_OPEN_RE.sub(r"\\[\\[", seg)
            parts.append(seg)
        parts.append(m.group(0))
        pos = m.end()
    tail = chunk[pos:]
    if tail:
        if not allow_remote_images:
            tail = _neutralize_remote_images_prose(tail, ref_defs=ref_defs)
        tail = _UNESCAPED_WIKILINK_OPEN_RE.sub(r"\\[\\[", tail)
        parts.append(tail)
    return "".join(parts)


def sanitize_imported_markdown(text: str, *, allow_remote_images: bool = False) -> str:
    """Sanitize raw imported chat text outside fenced and inline code blocks.

    - Escapes ``<!-- liberate:`` everywhere so only Liberate can emit control markers.
    - Closes any unclosed CommonMark fenced code block so one message can never swallow
      subsequent messages or markers.
    - Escapes ``[[`` outside code blocks so raw chat quotes never spoof wikilinks/relationships.
    - Neutralizes remote Markdown images (inline, nested brackets, angle-bracketed URLs,
      defined reference-style images) and external-loading HTML tags (single-/multiline,
      closed/unclosed) in strictly O(n) time unless *allow_remote_images* is True.
    """
    if not text:
        return text
    text = close_unclosed_fences(escape_liberate_markers(text))
    ref_defs = {} if allow_remote_images else _collect_md_ref_defs(text)
    lines = text.split("\n")
    mask = _code_fence_line_mask(lines)
    out_chunks: list[str] = []
    prose_buf: list[str] = []
    for line, is_code in zip(lines, mask, strict=True):
        if is_code:
            if prose_buf:
                out_chunks.append(
                    _sanitize_prose_chunk(
                        "\n".join(prose_buf),
                        allow_remote_images=allow_remote_images,
                        ref_defs=ref_defs,
                    )
                )
                prose_buf = []
            out_chunks.append(line)
        else:
            prose_buf.append(line)
    if prose_buf:
        out_chunks.append(
            _sanitize_prose_chunk(
                "\n".join(prose_buf),
                allow_remote_images=allow_remote_images,
                ref_defs=ref_defs,
            )
        )
    return "\n".join(out_chunks)


def _sanitize_heading_text(text: str, *, allow_remote_images: bool = False) -> str:
    """Sanitize a chat title, artifact title, or attachment name for Markdown headings."""
    single_line = re.sub(r"[\r\n]+", " ", text or "").strip()
    return sanitize_imported_markdown(single_line, allow_remote_images=allow_remote_images)


_IMAGE_EXTS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".bmp", ".heic", ".heif", ".tif", ".tiff"}
)


def _format_media_placeholder(att: AttachmentRef) -> str:
    """Format a safe in-note placeholder such as ``_[Image: diagram.png]_``."""
    raw_name = (att.filename or att.original_path or "media").strip()
    safe_name = re.sub(r"[\r\n\[\]*`<>|]+", " ", raw_name).strip() or "media"
    ftype = (att.file_type or "").lower()
    ext = Path(raw_name).suffix.lower()
    is_img = "image" in ftype or ext in _IMAGE_EXTS
    label = "Image" if is_img else "Media"
    return f"_[{label}: {safe_name}]_"


def _render_alternate_branches_md(
    conv: NormalizedConversation,
    *,
    allow_remote_images: bool = False,
) -> tuple[str, str]:
    """Render verified alternate-branch Markdown block and its SHA-256 digest."""
    if not conv.alternate_branches:
        return "", "none"
    is_group = bool(conv.is_group_chat or conv.metadata.get("group_chat"))
    lines: list[str] = ["## Alternate Branches", ""]
    for branch in conv.alternate_branches:
        lines += [f"### Alternate Branch {branch.branch_index}", ""]
        for m in branch.messages:
            if is_group and m.role == "user":
                speaker = "Participant (author not in export)"
            else:
                speaker = {
                    "user": "User",
                    "assistant": "Assistant",
                    "system": "System",
                    "tool": "Tool",
                }.get(m.role, m.role.title())
            tag = " _(reasoning)_" if m.is_reasoning else ""
            safe_content = sanitize_imported_markdown(
                m.content, allow_remote_images=allow_remote_images
            )
            if safe_content.lstrip().startswith(("```", "~~~")):
                lines.append(f"**{speaker}{tag}:**")
                lines.append("")
                lines.append(safe_content)
            else:
                lines.append(f"**{speaker}{tag}:** {safe_content}")
            lines.append("")
    return render_alternate_branches_section("\n".join(lines).rstrip())


def _body(
    conv: NormalizedConversation,
    *,
    allow_remote_images: bool = False,
    excluded_media_refs: set[str] | None = None,
) -> tuple[str, str]:
    safe_title = _sanitize_heading_text(conv.title, allow_remote_images=allow_remote_images)
    lines = [f"# {safe_title}", ""]
    meta = [f"**Source:** {conv.source}"]
    if conv.created_at:
        meta.append(f"**Date:** {conv.created_at[:10]}")
    if conv.model:
        meta.append(f"**Model:** {conv.model}")
    if conv.kind == "conversation":
        meta.append(f"**Messages:** {conv.message_count}")
        if conv.alternate_branches:
            n_br = conv.omitted_branch_endpoints or len(conv.alternate_branches)
            n_bm = conv.omitted_branch_messages or sum(
                len(b.messages) for b in conv.alternate_branches
            )
            meta.append(f"**Alternate branches included:** {n_br} ({n_bm} messages)")
        elif conv.omitted_branch_endpoints or conv.omitted_branch_messages:
            meta.append(
                f"**Omitted branches:** {conv.omitted_branch_endpoints} "
                f"({conv.omitted_branch_messages} messages)"
            )
    lines.append(" | ".join(meta))
    lines.append("")
    if conv.summary:
        lines += [
            "## Summary",
            "",
            sanitize_imported_markdown(conv.summary, allow_remote_images=allow_remote_images),
            "",
        ]
    excluded_low = {r.lower() for r in (excluded_media_refs or ()) if isinstance(r, str)}
    media_by_msg: dict[int, list[str]] = {}
    orphan_media: list[str] = []
    for att in conv.attachments:
        if att.extracted_text or not (att.filename or att.original_path):
            continue
        if excluded_low:
            refs_check = [r for r in (att.original_path, att.filename) if isinstance(r, str) and r]
            if any(
                r.lower() in excluded_low or r.rsplit("/", 1)[-1].lower() in excluded_low
                for r in refs_check
            ):
                continue
        ph = _format_media_placeholder(att)
        m_idx = att.source_message_index
        if isinstance(m_idx, int) and 0 <= m_idx < len(conv.messages):
            media_by_msg.setdefault(m_idx, []).append(ph)
        else:
            orphan_media.append(ph)

    is_group = bool(conv.is_group_chat or conv.metadata.get("group_chat"))
    if conv.kind == "conversation":
        lines += ["## Conversation", ""]
        for m_idx, m in enumerate(conv.messages):
            if is_group and m.role == "user":
                speaker = "Participant (author not in export)"
            else:
                speaker = {
                    "user": "User",
                    "assistant": "Assistant",
                    "system": "System",
                    "tool": "Tool",
                }.get(m.role, m.role.title())
            tag = " _(reasoning)_" if m.is_reasoning else ""
            safe_content = sanitize_imported_markdown(
                m.content, allow_remote_images=allow_remote_images
            )
            placeholders = media_by_msg.get(m_idx, [])
            if safe_content.lstrip().startswith(("```", "~~~")):
                lines.append(f"**{speaker}{tag}:**")
                lines.append("")
                lines.append(safe_content)
            elif safe_content.strip():
                lines.append(f"**{speaker}{tag}:** {safe_content}")
            elif placeholders:
                lines.append(f"**{speaker}{tag}:** " + " ".join(placeholders))
                placeholders = []
            else:
                lines.append(f"**{speaker}{tag}:**")
            for ph in placeholders:
                lines.append(ph)
            lines.append("")
        if orphan_media:
            lines += ["## Media", ""]
            for ph in orphan_media:
                lines.append(f"- {ph}")
            lines.append("")
    else:
        for m in conv.messages:
            lines.append(
                sanitize_imported_markdown(m.content, allow_remote_images=allow_remote_images)
            )
            lines.append("")
    if conv.artifacts:
        lines += ["## Artifacts", ""]
        for art in conv.artifacts:
            safe_art_title = _sanitize_heading_text(
                art.title, allow_remote_images=allow_remote_images
            )
            lines += [f"### {safe_art_title}", ""]
            if art.incomplete:
                lines += [
                    f"> [!WARNING] Incomplete Canvas artifact: {art.skipped_updates} update(s) "
                    "were skipped during replay. Content may be outdated or incomplete.",
                    "",
                ]
            lines += [
                markdown_code_fence(escape_liberate_markers(art.content), art.media_type or ""),
                "",
            ]
    if conv.attachments:
        named = [att for att in conv.attachments if att.extracted_text]
        if named:
            lines += ["## Attachments", ""]
            for att in named:
                safe_att_name = _sanitize_heading_text(
                    att.filename, allow_remote_images=allow_remote_images
                )
                lines += [
                    f"### {safe_att_name}",
                    "",
                    sanitize_imported_markdown(
                        att.extracted_text or "", allow_remote_images=allow_remote_images
                    ),
                    "",
                ]
    alt_block, alt_sha = _render_alternate_branches_md(
        conv, allow_remote_images=allow_remote_images
    )
    if alt_block:
        lines += [alt_block, ""]
    return "\n".join(lines), alt_sha


def _artifact_note_body(
    art: EmbeddedArtifact,
    conv: NormalizedConversation,
    *,
    allow_remote_images: bool = False,
) -> str:
    safe_art_title = _sanitize_heading_text(art.title, allow_remote_images=allow_remote_images)
    safe_conv_title = _sanitize_heading_text(conv.title, allow_remote_images=allow_remote_images)
    lines = [
        f"# {safe_art_title}",
        "",
        f"**Source:** {conv.source} | **From conversation:** {safe_conv_title}",
        "",
    ]
    if art.incomplete:
        lines += [
            f"> [!WARNING] Incomplete Canvas artifact: {art.skipped_updates} update(s) "
            "were skipped during replay. Content may be outdated or incomplete.",
            "",
        ]
    lines.append(markdown_code_fence(escape_liberate_markers(art.content), art.media_type or ""))
    return "\n".join(lines)


def _seed_registry_from_vault(
    vault_dir: Path,
) -> tuple[
    SlugRegistry,
    dict[str, str],
    dict[str, str],
    dict[str, str],
    dict[str, VaultNote],
    dict[tuple[str, str, str], VaultNote],
]:
    """Load existing vault notes so resumed jobs & extract preserve slugs, edits, and links."""
    existing = read_vault(vault_dir)
    id_to_slug: dict[str, str] = {}
    # Reserve root report filenames so notes titled "Index" / "Graph Report" never collide.
    used_slugs: set[str] = {"index", "graph_report"}
    title_map: dict[str, str] = {}
    project_uuid_to_slug: dict[str, str] = {}
    project_name_to_slug: dict[str, str] = {}
    existing_by_id: dict[str, VaultNote] = {}
    existing_by_src_id: dict[tuple[str, str, str], VaultNote] = {}

    for note in existing:
        used_slugs.add(note.slug)
        title_map[note.slug] = note.title
        if note.id:
            if note.source:
                existing_by_src_id.setdefault((note.source, note.note_type, note.id), note)
            if note.id not in id_to_slug:
                id_to_slug[note.id] = note.slug
                existing_by_id[note.id] = note
        if note.note_type == "project":
            puuid = str(note.frontmatter.get("project_uuid") or "").strip()
            if puuid:
                project_uuid_to_slug[puuid] = note.slug
            pname = str(note.frontmatter.get("project") or note.title).strip().lower()
            if pname:
                project_name_to_slug[pname] = note.slug

    return (
        SlugRegistry(id_to_slug, used_slugs),
        title_map,
        project_uuid_to_slug,
        project_name_to_slug,
        existing_by_id,
        existing_by_src_id,
    )


def init_obsidian_plugin_config(vault_dir: Path, *, preserve_existing: bool = False) -> Path:
    """Write ``.obsidian/plugins/wikilink-types/data.json`` with the 24 types."""
    cfg_path = vault_dir / ".obsidian" / "plugins" / "wikilink-types" / "data.json"
    if not (preserve_existing and cfg_path.exists()):
        write_text_if_changed(
            cfg_path, json.dumps(_OBSIDIAN_WIKILINK_TYPES_CONFIG, indent=2) + "\n"
        )
    return cfg_path


def write_file(
    conv: NormalizedConversation,
    out_dir: Path,
    importance: float,
    tag_prefix: str = "",
    *,
    slug: str | None = None,
    relationships: Mapping[str, list[str]] | None = None,
    title_map: Mapping[str, str] | None = None,
    stable_id: str | None = None,
    existing_note: VaultNote | None = None,
    allow_remote_images: bool = False,
    excluded_media_refs: set[str] | None = None,
) -> Path:
    note_type = _note_type_for_conv(conv)
    if existing_note is not None and existing_note.path.exists():
        path = existing_note.path
        final_slug = existing_note.slug
    else:
        target_dir = _subdir_for_conv(conv, Path(out_dir))
        ensure_private_dir(target_dir)
        if slug is None:
            reg = SlugRegistry()
            stem = reg.allocate(conv.id, conv.title, fallback=conv.id)
            existing_cf = {p.name.casefold() for p in target_dir.iterdir()}
            candidate = f"{stem}.md"
            n = 2
            while candidate.casefold() in existing_cf or (target_dir / candidate).exists():
                candidate = f"{stem}-{n}.md"
                n += 1
            path = target_dir / candidate
            final_slug = path.stem
        else:
            final_slug = slug
            path = target_dir / f"{final_slug}.md"

    fm = _frontmatter(conv, note_type, importance, tag_prefix, stable_id=stable_id)
    raw_body, alt_sha = _body(
        conv,
        allow_remote_images=allow_remote_images,
        excluded_media_refs=excluded_media_refs,
    )
    if alt_sha != "none":
        fm["liberate_alt_branches_sha256"] = alt_sha
    merged_fm, final_body, merged_rels, was_edited = _merge_existing_note_preservations(
        fm,
        raw_body,
        {k: list(v) for k, v in (relationships or {}).items()},
        existing_note,
    )
    content = render_note(
        merged_fm,
        final_body,
        relationships=merged_rels,
        title_map=title_map,
        self_slug=final_slug,
        strip_existing_relationships=was_edited,
        record_rel_digest=True,
    )
    write_text_if_changed(path, content)
    return path


def _item_slug_seed(content: str, fallback: str, max_chars: int = 72) -> str:
    """Derive a concise title/slug seed without ever chopping mid-word."""
    first_line = (content or "").strip().splitlines()[0] if content else ""
    first_sentence = first_line.split(". ", 1)[0].strip()
    if not first_sentence:
        return fallback
    if len(first_sentence) <= max_chars:
        return first_sentence
    clipped = first_sentence[:max_chars]
    if " " in clipped:
        clipped = clipped.rsplit(" ", 1)[0]
    cleaned = clipped.rstrip(" ,;:-_/")
    return cleaned or first_sentence[:max_chars]


def _extract_bullet_facts(body: str, *, expected_rel_sha: str | None = None) -> list[str]:
    """Extract bullet facts preserving multiline indented continuations."""
    clean = strip_relationships_section(body, expected_rel_sha=expected_rel_sha)
    facts: list[str] = []
    for ln in clean.splitlines():
        raw_s = ln.rstrip()
        stripped = raw_s.strip()
        if stripped.startswith("- ") and len(stripped) > 2:
            facts.append(stripped[2:].strip())
        elif (
            facts and stripped and (raw_s.startswith(("  ", "\t")) or not stripped.startswith("#"))
        ):
            facts[-1] = facts[-1] + "\n  " + stripped
    return facts


def write_extracted(
    items,
    entities,
    merge_candidates,
    out_dir: Path,
    tag_prefix: str = "",
    relationships=None,
    *,
    meta_dir: Path | None = None,
    write_reports: bool = False,
    preserve_existing_reports: bool = False,
    written_paths_out: set[str] | None = None,
    content_overrides_out: dict[str, Any] | None = None,
) -> int:
    """Write Extract-mode notes with human-readable slugs, valid Penfield frontmatter,
    provenance links back to source conversations, and dual-write obsidian-wikilink-types edges."""
    out_dir = Path(out_dir)
    relationships = relationships or []
    reg, title_map, _, _, existing_by_id, existing_by_src_id = _seed_registry_from_vault(out_dir)

    # Source-qualified conversation lookup so two providers sharing a bare conversation ID
    # NEVER cross-link extracted provenance to the wrong source!
    src_conv_to_slug: dict[tuple[str, str], str] = {}
    conv_id_sources: dict[str, set[str]] = {}
    for (esrc, ent_nt, eid), enote in existing_by_src_id.items():
        if ent_nt in ("conversation", "design_chat", "group_chat"):
            src_conv_to_slug[(esrc, eid)] = enote.slug
            conv_id_sources.setdefault(eid, set()).add(esrc)

    def _lookup_existing_item(item: Any, note_type: str) -> tuple[VaultNote | None, str]:
        item_src = (getattr(item, "source", None) or "").strip()
        if item_src:
            hit = existing_by_src_id.get((item_src, note_type, item.id))
            if hit is not None:
                return hit, hit.id
            scoped_id = f"{item_src}::{item.id}"
            hit_scoped = existing_by_src_id.get((item_src, note_type, scoped_id))
            if hit_scoped is not None:
                return hit_scoped, hit_scoped.id
            nt_scoped_id = f"{item_src}::{note_type}::{item.id}"
            hit_nt = existing_by_src_id.get((item_src, note_type, nt_scoped_id))
            if hit_nt is not None:
                return hit_nt, hit_nt.id
            cand = existing_by_id.get(item.id)
            if cand is not None:
                # Require exact (source, note_type, id) match — NEVER cross-adopt note_types!
                if (cand.source or "").strip() == item_src and cand.note_type == note_type:
                    return cand, cand.id
                return None, (
                    nt_scoped_id if (cand.source or "").strip() == item_src else scoped_id
                )
            return None, item.id
        cand = existing_by_id.get(item.id)
        if cand is not None:
            if not (cand.source or "").strip() and cand.note_type == note_type:
                return cand, cand.id
            return None, f"local::{note_type}::{item.id}"
        return None, item.id

    item_slugs: dict[str, str] = {}
    item_existing: dict[str, VaultNote | None] = {}
    item_eff_ids: dict[str, str] = {}
    for item in items:
        note_type = getattr(item, "note_type", None) or (
            "decision"
            if item.type == "conversation"
            else ("preference" if "preference" in (item.tags or []) else item.type)
        )
        raw_content = item.content
        explicit_title = (getattr(item, "title", None) or "").strip()
        seed = explicit_title or _item_slug_seed(raw_content, item.id)
        existing, eff_id = _lookup_existing_item(item, note_type)
        item_existing[item.id] = existing
        item_eff_ids[item.id] = eff_id
        if existing is not None and existing.path.exists():
            slug = existing.slug
        else:
            alloc_key = eff_id if eff_id != item.id else item.id
            slug = reg.allocate(alloc_key, seed, fallback=alloc_key)
        item_slugs[item.id] = slug
        title_map[slug] = explicit_title or _item_slug_seed(raw_content, slug)

    entity_slugs: dict[str, str] = {}
    for ent in entities:
        ent_name = ent.name
        slug = reg.allocate(ent.id, ent_name, fallback=ent.id)
        entity_slugs[ent.id] = slug
        title_map[slug] = ent_name

    id_to_slug = reg.all_mappings()
    id_to_slug.update(item_slugs)
    id_to_slug.update(entity_slugs)

    edges: dict[str, dict[str, list[str]]] = {}
    for rel in relationships:
        src_slug = id_to_slug.get(rel.from_id)
        dst_slug = id_to_slug.get(rel.to_id)
        if src_slug and dst_slug and src_slug != dst_slug:
            edges.setdefault(rel.from_id, {}).setdefault(rel.type, []).append(dst_slug)

    written = 0
    for item in items:
        note_type = getattr(item, "note_type", None) or (
            "decision"
            if item.type == "conversation"
            else ("preference" if "preference" in (item.tags or []) else item.type)
        )
        existing = item_existing[item.id]
        eff_id = item_eff_ids[item.id]
        if existing is not None and existing.path.exists():
            out_path = existing.path
            slug = existing.slug
        else:
            sub = _EXTRACTED_DIRS.get(note_type, _EXTRACTED_DIRS.get(item.type, "facts"))
            d = out_dir / "extracted" / sub
            ensure_private_dir(d)
            slug = item_slugs[item.id]
            out_path = d / f"{slug}.md"

        item_rels = {k: list(v) for k, v in edges.get(item.id, {}).items()}
        src_conv_id = getattr(item, "source_conversation_id", None)
        item_src = (getattr(item, "source", None) or "").strip()
        src_conv_slug: str | None = None
        if src_conv_id:
            if item_src:
                src_conv_slug = src_conv_to_slug.get((item_src, src_conv_id))
                if src_conv_slug is None:
                    owners = conv_id_sources.get(src_conv_id, set())
                    if not owners or item_src in owners:
                        src_conv_slug = id_to_slug.get(src_conv_id)
            else:
                src_conv_slug = id_to_slug.get(src_conv_id)

        raw_item_tags = [str(t) for t in (item.tags or ["imported"])]
        tags = normalize_tags(raw_item_tags, prefix=tag_prefix) or ["imported"]
        item_content = item.content
        fm: dict[str, Any] = {
            "id": eff_id,
            "type": penfield_type_for(item.type),
            "note_type": note_type,
            "title": title_map[slug],
            "importance": round(item.importance, 3),
            "confidence": round(item.confidence, 3),
            "tags": tags,
        }
        if src_conv_slug:
            fm["source_conversation"] = f"[[{src_conv_slug}]]"
        if isinstance(src_conv_id, str) and src_conv_id.strip():
            fm["source_conversation_id"] = src_conv_id.strip()
        src_conv_ids = getattr(item, "source_conversation_ids", None)
        if isinstance(src_conv_ids, list) and len(src_conv_ids) > 1:
            fm["source_conversations"] = list(src_conv_ids)
            fm["source_conversation_ids"] = list(src_conv_ids)
        if getattr(item, "source", None):
            fm["source"] = item.source
        if getattr(item, "created_at", None):
            fm["created"] = item.created_at

        merged_fm, final_body, merged_rels, was_edited = _merge_existing_note_preservations(
            fm,
            item_content,
            item_rels,
            existing,
        )
        rendered = render_note(
            merged_fm,
            final_body,
            relationships=merged_rels,
            title_map=title_map,
            self_slug=slug,
            strip_existing_relationships=was_edited,
            record_rel_digest=True,
        )
        write_text_if_changed(out_path, rendered)
        if written_paths_out is not None:
            written_paths_out.add(out_path.relative_to(out_dir).as_posix())
        written += 1

    for ent in entities:
        existing = existing_by_id.get(ent.id)
        if existing is not None and existing.path.exists():
            out_path = existing.path
            slug = existing.slug
        else:
            d = out_dir / "entities"
            ensure_private_dir(d)
            slug = entity_slugs[ent.id]
            out_path = d / f"{slug}.md"

        ent_rels = {k: list(v) for k, v in edges.get(ent.id, {}).items()}
        ent_name = title_map[slug]
        ent_type = str(ent.type)
        current_run_facts = [str(f) for f in ent.facts]
        ent_facts = list(current_run_facts)
        eff_conv_count = ent.conversation_count
        existing_edited = existing is not None and _note_was_user_edited(existing)
        if existing is not None:
            raw_prev_cnt = existing.frontmatter.get("conversations")
            if isinstance(raw_prev_cnt, int) and not isinstance(raw_prev_cnt, bool):
                eff_conv_count = max(raw_prev_cnt, eff_conv_count)
        if existing is not None and not existing_edited:
            prev_rel_sha = existing.frontmatter.get("liberate_rel_sha256")
            prev_facts = _extract_bullet_facts(
                existing.body,
                expected_rel_sha=prev_rel_sha if isinstance(prev_rel_sha, str) else None,
            )
            merged_facts: list[str] = []
            seen_low: set[str] = set()
            for f in [*prev_facts, *ent_facts]:
                key = f.strip().lower()
                if key and key not in seen_low:
                    seen_low.add(key)
                    merged_facts.append(f.strip())
            ent_facts = merged_facts

        fm = {
            "id": ent.id,
            "type": "reference",
            "note_type": "entity",
            "title": ent_name,
            "entity_type": ent_type,
            "conversations": eff_conv_count,
            "tags": normalize_tags(["imported", "entity", ent_type], prefix=tag_prefix)
            or ["imported", "entity"],
        }
        ent_source = str(getattr(ent, "source", "") or "").strip()
        if ent_source:
            fm["source"] = ent_source
        ent_src_cids = [
            str(x).strip()
            for x in (getattr(ent, "source_conversation_ids", None) or [])
            if isinstance(x, str) and x.strip()
        ]
        if existing is not None:
            prev_cids = existing.frontmatter.get("source_conversation_ids")
            if isinstance(prev_cids, list):
                for pc in prev_cids:
                    pcs = str(pc).strip()
                    if pcs and pcs not in ent_src_cids:
                        ent_src_cids.append(pcs)
        if ent_src_cids:
            fm["source_conversation_ids"] = sorted(set(ent_src_cids))
        body = f"# {ent_name}\n\n" + "\n".join(f"- {f}" for f in ent_facts)
        merged_fm, final_body, merged_rels, was_edited = _merge_existing_note_preservations(
            fm,
            body,
            ent_rels,
            existing,
        )
        # Preserve max conversation count & surface genuinely new facts on edited entity profiles!
        if was_edited and existing is not None:
            merged_fm["conversations"] = eff_conv_count
            prev_rel_sha = merged_fm.get("liberate_rel_sha256")
            clean_existing = strip_relationships_section(
                final_body,
                expected_rel_sha=prev_rel_sha if isinstance(prev_rel_sha, str) else None,
            ).rstrip()
            existing_bullets = {
                pf.strip().lower()
                for pf in _extract_bullet_facts(
                    clean_existing,
                    expected_rel_sha="none",
                )
            }
            existing_lines_low = {
                ln.strip().lstrip("-*• ").strip().lower() for ln in clean_existing.splitlines()
            }
            add_bullets = [
                f"- {f.strip()}"
                for f in ent_facts
                if f.strip()
                and f.strip().lower() not in existing_bullets
                and f.strip().lower() not in existing_lines_low
            ]
            if add_bullets:
                final_body = (clean_existing + "\n" + "\n".join(add_bullets)).strip() + "\n"
                was_edited = False  # clean_existing already stripped owned rel block safely
        rendered = render_note(
            merged_fm,
            final_body,
            relationships=merged_rels,
            title_map=title_map,
            self_slug=slug,
            strip_existing_relationships=was_edited,
            record_rel_digest=True,
        )
        write_text_if_changed(out_path, rendered)
        rel_out = out_path.relative_to(out_dir).as_posix()
        # Keep local vault entity accumulated with all history + human annotations, while
        # isolating current-run bundle/push content + clean metadata when an existing entity
        # was merged/edited! Skip adding empty-fact entities to current-run written_paths_out.
        if current_run_facts:
            if written_paths_out is not None:
                written_paths_out.add(rel_out)
            if content_overrides_out is not None and existing is not None:
                content_overrides_out[rel_out] = {
                    "body": f"# {ent_name}\n\n" + "\n".join(f"- {f}" for f in current_run_facts),
                    "title": ent_name,
                    "tags": list(fm["tags"]),
                    "conversations": ent.conversation_count,
                    "entity_type": ent_type,
                    "relationships": {k: list(v) for k, v in ent_rels.items()},
                    "metadata": {
                        "slug": slug,
                        "vault_path": rel_out,
                        "note_type": "entity",
                        "title": ent_name,
                        "entity_type": ent_type,
                        "conversations": ent.conversation_count,
                    },
                }
        written += 1

    m_dir = Path(meta_dir) if meta_dir is not None else out_dir / "meta"
    ensure_private_dir(m_dir)
    atomic_write_text(m_dir / "merge_candidates.json", json.dumps(merge_candidates, indent=2))
    if write_reports:
        write_vault_reports(out_dir, preserve_existing=preserve_existing_reports)
    return written


def assign_stable_ids(
    kept: list[tuple[NormalizedConversation, float]],
) -> list[tuple[NormalizedConversation, float, str]]:
    """Assign deterministic per-batch stable IDs (id, id#2, ...) shared by DNR & vault writer.

    Honors pre-assigned ``conv.metadata["stable_id"]`` (set before ``--since``/``--skip-*``
    filtering) so filtering out an earlier duplicate never renames ``a#2`` back to ``a``.
    """
    batch_seen_ids: set[str] = set()
    out: list[tuple[NormalizedConversation, float, str]] = []
    for conv, imp in kept:
        preset = conv.metadata.get("stable_id") if isinstance(conv.metadata, dict) else None
        base_id = preset if isinstance(preset, str) and preset.strip() else conv.id
        stable_id = base_id
        if stable_id in batch_seen_ids:
            n = 2
            while f"{base_id}#{n}" in batch_seen_ids:
                n += 1
            stable_id = f"{base_id}#{n}"
        batch_seen_ids.add(stable_id)
        out.append((conv, imp, stable_id))
    return out


def write_vault(
    kept: list[tuple[NormalizedConversation, float]],
    all_conversations: list[NormalizedConversation],
    triage_results,
    out_dir: Path,
    tag_prefix: str = "",
    write_media_manifest: bool | None = None,
    *,
    meta_dir: Path | None = None,
    archive_media: list[dict[str, Any]] | None = None,
    excluded_media_refs: set[str] | None = None,
    init_obsidian: bool = False,
    write_reports: bool = True,
    preserve_existing_reports: bool = False,
    is_temp_vault: bool = False,
    allow_remote_images: bool = False,
    partial_info: dict[str, Any] | None = None,
) -> VaultStats:
    """Write items into an open Obsidian + Penfield-compatible Markdown vault."""
    out_dir = Path(out_dir)
    ensure_private_dir(out_dir)
    stats = VaultStats()
    media: list[dict[str, Any]] = []

    (
        reg,
        title_map,
        project_uuid_to_slug,
        project_name_to_slug,
        existing_by_id,
        existing_by_src_id,
    ) = _seed_registry_from_vault(out_dir)

    # Pass 1: allocate deterministic slugs for every item (disambiguating duplicate IDs in batch).
    allocated: list[tuple[NormalizedConversation, float, str, str, VaultNote | None]] = []
    for conv, importance, stable_id in assign_stable_ids(kept):
        conv_note_type = _note_type_for_conv(conv)

        existing = existing_by_src_id.get((conv.source, conv_note_type, stable_id))
        if existing is None:
            cand = existing_by_id.get(stable_id)
            if (
                cand is not None
                and (not cand.source or cand.source == conv.source)
                and cand.note_type == conv_note_type
            ):
                existing = cand

        if existing is not None:
            slug = existing.slug
        else:
            alloc_key = (
                f"{conv.source}::{conv_note_type}::{stable_id}"
                if stable_id in existing_by_id
                else stable_id
            )
            slug = reg.allocate(alloc_key, conv.title, fallback=stable_id)
        title_map[slug] = (
            existing.title if (existing and _note_was_user_edited(existing)) else conv.title
        )
        stats.allocated_slugs[stable_id] = slug
        stats.written_ids.add(stable_id)
        stats.allocated_items.append((conv, importance, stable_id, slug))
        allocated.append((conv, importance, stable_id, slug, existing))

        if conv.kind == "project":
            puuid = str(conv.metadata.get("project_uuid") or "").strip()
            if puuid:
                project_uuid_to_slug[puuid] = slug
            pname = str(conv.metadata.get("project") or conv.title).strip().lower()
            if pname:
                project_name_to_slug[pname] = slug

    excluded_refs_low = {r.lower() for r in (excluded_media_refs or ()) if isinstance(r, str)}

    def _att_is_excluded(att_obj) -> bool:
        if not excluded_refs_low:
            return False
        for raw_ref in (att_obj.original_path, att_obj.filename):
            if not isinstance(raw_ref, str) or not raw_ref.strip():
                continue
            cand = raw_ref.strip()
            checks = [cand]
            if "://" in cand:
                checks.append(cand.split("://", 1)[1].strip("/"))
            for c in list(checks):
                base_c = c.rsplit("/", 1)[-1]
                checks.append(base_c)
                checks.append(Path(base_c).stem)
            if any(v.lower() in excluded_refs_low for v in checks if v):
                return True
        return False

    # Pass 2: write notes with deterministic structural relationships (even in zero-LLM mode).
    for conv, importance, stable_id, slug, existing in allocated:
        note_type = _note_type_for_conv(conv)
        okf_type = penfield_type_for(note_type)
        rels: dict[str, list[str]] = {}

        if conv.kind != "project":
            puuid = str(conv.metadata.get("project_uuid") or "").strip()
            pname = str(conv.metadata.get("project") or "").strip().lower()
            proj_slug = (project_uuid_to_slug.get(puuid) if puuid else None) or (
                project_name_to_slug.get(pname) if pname else None
            )
            if proj_slug and proj_slug != slug:
                rels.setdefault("part_of", []).append(proj_slug)

        if existing is not None and _note_was_user_edited(existing):
            stats.preserved_edited += 1

        written_path = write_file(
            conv,
            out_dir,
            importance,
            tag_prefix,
            slug=slug,
            relationships=rels,
            title_map=title_map,
            stable_id=stable_id,
            existing_note=existing,
            allow_remote_images=allow_remote_images,
            excluded_media_refs=excluded_media_refs,
        )
        stats.written_paths.add(written_path.relative_to(out_dir).as_posix())
        stats.files_written += 1
        stats.by_type[okf_type] = stats.by_type.get(okf_type, 0) + 1
        stats.by_note_type[note_type] = stats.by_note_type.get(note_type, 0) + 1
        clean_conv_rels = normalize_relationships(rels, self_slug=slug)
        stats.relationships_written += sum(len(v) for v in clean_conv_rels.values())

        # Standalone artifact notes with source-qualified IDs (`artifact::<source>::<id>::<idx>`)
        # and deterministic `documents` -> parent conversation link.
        if conv.artifacts:
            art_dir = out_dir / "artifacts"
            ensure_private_dir(art_dir)
            for idx_art, art in enumerate(conv.artifacts):
                art_id = f"artifact::{conv.source}::{stable_id}::{idx_art}"
                art_existing = existing_by_src_id.get((conv.source, "artifact", art_id))
                art_title = f"{art.title} ({conv.title})"
                if art_existing is not None and art_existing.path.exists():
                    art_slug = art_existing.slug
                    art_path = art_existing.path
                else:
                    art_slug = reg.allocate(art_id, art_title, fallback=art.title)
                    art_path = art_dir / f"{art_slug}.md"

                title_map[art_slug] = (
                    art_existing.title
                    if (art_existing and _note_was_user_edited(art_existing))
                    else art_title
                )
                art_rels = {"documents": [slug]} if slug != art_slug else {}
                art_tags = ["imported", conv.source, "artifact"]
                if art.media_type:
                    art_tags.append(art.media_type)
                art_fm: dict[str, Any] = {
                    "id": art_id,
                    "type": "reference",
                    "note_type": "artifact",
                    "title": art_title,
                    "source": conv.source,
                    "source_conversation": f"[[{slug}]]",
                    "importance": round(importance, 3),
                    "tags": normalize_tags(art_tags, prefix=tag_prefix) or ["imported", "artifact"],
                }
                if conv.created_at:
                    art_fm["created"] = conv.created_at
                if art.tool:
                    art_fm["artifact_tool"] = art.tool
                if art.incomplete:
                    art_fm["incomplete"] = True
                if conv.do_not_remember:
                    art_fm["do_not_remember"] = True
                merged_afm, final_abody, merged_arels, a_edited = (
                    _merge_existing_note_preservations(
                        art_fm,
                        _artifact_note_body(art, conv, allow_remote_images=allow_remote_images),
                        art_rels,
                        art_existing,
                    )
                )
                if conv.do_not_remember:
                    merged_afm["do_not_remember"] = True
                if a_edited:
                    stats.preserved_edited += 1
                clean_arels = normalize_relationships(merged_arels, self_slug=art_slug)
                art_rendered = render_note(
                    merged_afm,
                    final_abody,
                    relationships=clean_arels,
                    title_map=title_map,
                    self_slug=art_slug,
                    strip_existing_relationships=a_edited,
                    record_rel_digest=True,
                )
                write_text_if_changed(art_path, art_rendered)
                stats.written_ids.add(art_id)
                stats.written_paths.add(art_path.relative_to(out_dir).as_posix())
                stats.files_written += 1
                stats.artifacts_written += 1
                stats.by_type["reference"] = stats.by_type.get("reference", 0) + 1
                stats.by_note_type["artifact"] = stats.by_note_type.get("artifact", 0) + 1
                stats.relationships_written += sum(len(v) for v in clean_arels.values())

        for att in conv.attachments:
            if (att.original_path or att.filename) and not att.extracted_text:
                if _att_is_excluded(att):
                    continue
                media.append(
                    {
                        "filename": att.filename,
                        "file_type": att.file_type,
                        "original_path": att.original_path,
                        "conversation_id": conv.id,
                        "source_message_index": att.source_message_index,
                    }
                )

    extra_archive_media = list(archive_media or [])
    stats.media_refs = len(media) + len(extra_archive_media)
    stats.skipped = sum(1 for r in triage_results if not r.keep)

    if init_obsidian:
        init_obsidian_plugin_config(out_dir, preserve_existing=preserve_existing_reports)

    health: dict[str, Any] = {
        "total_source_items": len(all_conversations),
        "notes_written_this_run": stats.files_written,
        "preserved_user_edited_notes": stats.preserved_edited,
        "skipped_by_triage": stats.skipped,
        "artifacts_extracted": stats.artifacts_written,
        "media_references": stats.media_refs,
    }

    if write_reports:
        write_vault_reports(
            out_dir,
            pipeline_health=health,
            preserve_existing=preserve_existing_reports,
            partial_info=partial_info,
        )

    m_dir = Path(meta_dir) if meta_dir is not None else out_dir / "meta"
    ensure_private_dir(m_dir)
    should_write_manifest = (
        bool(media or extra_archive_media)
        if write_media_manifest is None
        else bool(write_media_manifest)
    )
    if should_write_manifest:
        atomic_write_text(
            m_dir / "media_manifest.json",
            json.dumps({"media_files": media, "archive_media": extra_archive_media}, indent=2),
            mode=0o600,
        )
    atomic_write_text(
        m_dir / "triage.json",
        json.dumps(
            [
                {"id": r.conversation.id, "score": r.score, "keep": r.keep, "reason": r.reason}
                for r in triage_results
            ],
            indent=2,
        ),
    )
    stats_payload: dict[str, Any] = {
        "total_items": len(all_conversations),
        "files_written": stats.files_written,
        "preserved_edited": stats.preserved_edited,
        "artifacts_written": stats.artifacts_written,
        "relationships_written": stats.relationships_written,
        "skipped": stats.skipped,
        "by_type": stats.by_type,
        "by_note_type": stats.by_note_type,
        "media_refs": stats.media_refs,
    }
    atomic_write_text(m_dir / "stats.json", json.dumps(stats_payload, indent=2))
    manifest_payload: dict[str, Any] = {
        "vault_dir": None if is_temp_vault else str(out_dir),
        "files": stats.files_written,
        "by_type": stats.by_type,
        "by_note_type": stats.by_note_type,
    }
    atomic_write_text(m_dir / "manifest.json", json.dumps(manifest_payload, indent=2))
    return stats
