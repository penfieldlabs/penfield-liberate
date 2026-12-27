"""Canonical Vault-as-IR reader, parser, and dual-write Markdown/YAML renderer.

Implements the exact ``obsidian-wikilink-types`` inline+frontmatter contract and
``penfield-import`` frontmatter contract using only stdlib + PyYAML.
"""

from __future__ import annotations

import hashlib
import json
import os
import posixpath
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .schema import (
    EXTRACTED_GOLD_NOTE_TYPES,
    ORE_NOTE_TYPES,
    PENFIELD_WRITABLE_TYPES,
    TIER0_GOLD_NOTE_TYPES,
    VALID_REL_TYPES,
    normalize_tags,
    penfield_type_for,
    sanitize_wikilink_alias,
)
from .util import atomic_write_text, count_words, effective_content_length

DEFAULT_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".obsidian",
        "_meta",
        "_templates",
        "_penfield",
        "_config",
        "meta",
        "staging",
    }
)

REL_BLOCK_START = "<!-- liberate:relationships:start -->"
REL_BLOCK_END = "<!-- liberate:relationships:end -->"

_GOLD_NOTE_TYPES: frozenset[str] = TIER0_GOLD_NOTE_TYPES | EXTRACTED_GOLD_NOTE_TYPES
_VALID_REL_ALT = "|".join(sorted(VALID_REL_TYPES, key=len, reverse=True))

# Exact mirrors of obsidian-wikilink-types/src/parser.ts and src/sync.ts (ASCII \w in JS),
# ignoring backslash-escaped `\[[` wikilinks in imported raw transcript prose.
_WIKILINK_WITH_ALIAS_RE = re.compile(r"(?<!\\)\[\[([^\]|]+)\|([^\]]+)\]\]")
_WIKILINK_ANY_RE = re.compile(r"(?<!\\)\[\[([^\]|]+)(?:\|[^\]]+)?\]\]")
_EXACT_WIKILINK_RE = re.compile(r"^\[\[([^\]|]+)(?:\|[^\]]+)?\]\]$")
_AT_TYPE_RE = re.compile(r"(?:^|\s)@([A-Za-z0-9_-]+)", re.MULTILINE)
_FENCED_CODE_RE = re.compile(r"^(`{3,}|~{3,}).*\n[\s\S]*?\n\1[ \t]*$", re.MULTILINE)
_INLINE_CODE_RE = re.compile(r"(?<!`)(`+)(?!`)(?:(?!\1|\n\n)[\s\S])+?\1(?!`)")
_GENERATED_REL_LINE_RE = re.compile(
    rf"^- → \[\[[^\]|]+\|[^\]]*(?:^|\s)@(?:{_VALID_REL_ALT})(?=\s|\]\])[^\]]*\]\]$"
)


class _MergingSafeLoader(yaml.SafeLoader):
    """YAML SafeLoader that merges duplicate keys and disables YAML alias bombs."""

    def compose_node(self, parent, index):
        if self.check_event(yaml.AliasEvent):
            raise yaml.YAMLError("YAML aliases are disabled for security")
        return super().compose_node(parent, index)


def _merging_construct_mapping(
    loader: yaml.SafeLoader,
    node: yaml.MappingNode,
    deep: bool = False,
) -> dict[str, Any]:
    loader.flatten_mapping(node)
    result: dict[str, Any] = {}
    for key_node, value_node in node.value:
        if not isinstance(key_node, yaml.ScalarNode):
            raise ValueError("Frontmatter mapping keys must be scalar names")
        key = str(loader.construct_scalar(key_node))
        value = loader.construct_object(value_node, deep=True)
        if key not in result:
            result[key] = value
            continue
        existing = result[key]
        if isinstance(existing, list):
            if isinstance(value, list):
                existing.extend(value)
            else:
                existing.append(value)
        elif isinstance(value, list):
            result[key] = [existing, *value]
        else:
            result[key] = value
    return result


_MergingSafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _merging_construct_mapping,
)


def parse_yaml_frontmatter(text: str) -> dict[str, Any]:
    """Parse YAML frontmatter text with duplicate-key merging."""
    loaded = yaml.load(text, Loader=_MergingSafeLoader)
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError("Frontmatter must be a YAML mapping")
    return loaded


def split_frontmatter(content: str) -> tuple[dict[str, Any], str, bool]:
    """Split a Markdown document into ``(frontmatter_dict, body, has_frontmatter)``."""
    normalized = content.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    if not re.match(r"^---[ \t]*(?:\n|$)", normalized):
        return {}, normalized, False
    end_match = re.search(r"\n---[ \t]*(?:\n|$)", normalized[3:])
    if not end_match:
        return {}, normalized, False
    yaml_text = normalized[3 : 3 + end_match.start()]
    body = normalized[3 + end_match.end() :]
    fm = parse_yaml_frontmatter(yaml_text)
    return fm, body, True


_THEMATIC_BREAK_RE = re.compile(r"^(?:(?:\*[ \t]*){3,}|(?:-[ \t]*){3,}|(?:_[ \t]*){3,})$")
_LIST_MARKER_RE = re.compile(r"^([-*+]|\d{1,9}[.)])([ \t]+|$)")
_FENCE_OPEN_STR_RE = re.compile(r"^(`{3,}|~{3,})(.*)$")


def _leading_indent_and_rest(line: str) -> tuple[int, str]:
    """Return ``(column_indent, rest)`` expanding leading tabs to 4-space CommonMark tab stops."""
    col = 0
    idx = 0
    n = len(line)
    while idx < n:
        ch = line[idx]
        if ch == " ":
            col += 1
            idx += 1
        elif ch == "\t":
            col += 4 - (col % 4)
            idx += 1
        else:
            break
    return col, line[idx:]


def _parse_list_marker(rest: str, start_col: int) -> tuple[int, int, str] | None:
    """Parse a CommonMark bullet or ordered list marker starting at *start_col*.

    Returns ``(content_col, rem_col, remainder)`` or ``None`` if *rest* is not a list marker.
    """
    if not rest or _THEMATIC_BREAK_RE.match(rest):
        return None
    m = _LIST_MARKER_RE.match(rest)
    if m is None:
        return None
    marker = m.group(1)
    ws = m.group(2)
    after_marker_col = start_col + len(marker)
    rem = rest[m.end() :]
    if not ws:
        return after_marker_col + 1, after_marker_col + 1, ""
    col = after_marker_col
    for ch in ws:
        col = col + 1 if ch == " " else col + (4 - (col % 4))
    spaces_width = col - after_marker_col
    if not rem or spaces_width > 4:
        return after_marker_col + 1, col, rem
    return col, col, rem


def _scan_code_fences(lines: list[str]) -> tuple[list[bool], list[tuple[int, str]]]:
    """Scan CommonMark fenced code blocks, honoring list-item container termination.

    Returns ``(mask, closers)`` where:
    - ``mask[i]`` is True iff ``lines[i]`` belongs to a fenced code block (including its
      opening and closing delimiter lines).
    - ``closers`` is an ordered list of ``(insert_before_index, closing_fence_line)`` pairs
      to explicitly close any unclosed fences (either right before a list item ends on
      dedentation, or at EOF).
    """
    mask: list[bool] = []
    closers: list[tuple[int, str]] = []
    list_indents: list[int] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    fence_min_indent = 0
    fence_last_nonblank = 0

    for idx, line in enumerate(lines):
        col, rest = _leading_indent_and_rest(line)
        is_blank = rest == ""

        if in_fence:
            if not is_blank and fence_min_indent > 0 and col < fence_min_indent:
                # CommonMark: list item ended before this dedented line, so its code fence ended.
                closers.append(
                    (fence_last_nonblank + 1, f"{' ' * fence_min_indent}{fence_char * fence_len}")
                )
                in_fence = False
                fence_char = ""
                fence_len = 0
                fence_min_indent = 0
                # Fall through to process this dedented line outside the fence.
            else:
                mask.append(True)
                if not is_blank:
                    fence_last_nonblank = idx
                    rel = col - fence_min_indent
                    if 0 <= rel <= 3:
                        stripped_end = rest.rstrip(" \t")
                        if len(stripped_end) >= fence_len and set(stripped_end) == {fence_char}:
                            in_fence = False
                            fence_char = ""
                            fence_len = 0
                            fence_min_indent = 0
                continue

        if is_blank:
            mask.append(False)
            continue

        while list_indents and col < list_indents[-1]:
            list_indents.pop()

        cur_col = col
        cur_rest = rest
        while True:
            base_col = list_indents[-1] if list_indents else 0
            if cur_col - base_col > 3:
                break
            parsed_marker = _parse_list_marker(cur_rest, cur_col)
            if parsed_marker is None:
                break
            content_col, rem_col, rem = parsed_marker
            list_indents.append(content_col)
            cur_col = rem_col
            cur_rest = rem
            if not cur_rest:
                break

        base_col = list_indents[-1] if list_indents else 0
        if cur_rest and 0 <= cur_col - base_col <= 3:
            fm = _FENCE_OPEN_STR_RE.match(cur_rest)
            if fm is not None:
                fence_str, info = fm.group(1), fm.group(2)
                if not (fence_str[0] == "`" and "`" in info):
                    in_fence = True
                    fence_char = fence_str[0]
                    fence_len = len(fence_str)
                    fence_min_indent = base_col
                    fence_last_nonblank = idx
                    mask.append(True)
                    continue

        mask.append(False)

    if in_fence:
        insert_at = fence_last_nonblank + 1 if fence_min_indent > 0 else len(lines)
        closers.append((insert_at, f"{' ' * fence_min_indent}{fence_char * fence_len}"))

    return mask, closers


def _code_fence_line_mask(lines: list[str]) -> list[bool]:
    """Return a boolean mask indicating which lines are inside CommonMark fenced code blocks."""
    mask, _ = _scan_code_fences(lines)
    return mask


def strip_code_content(body: str) -> str:
    """Strip fenced and inline code from *body* (matching obsidian-wikilink-types/src/sync.ts)."""
    lines = body.split("\n")
    mask = _code_fence_line_mask(lines)
    kept_lines = ["" if is_code else line for line, is_code in zip(lines, mask, strict=True)]
    cleaned = "\n".join(kept_lines)
    cleaned = _INLINE_CODE_RE.sub("", cleaned)
    return cleaned


def parse_inline_typed_wikilinks(body: str) -> list[tuple[str, str]]:
    """Return ``[(target_slug, rel_type), ...]`` from inline ``[[target|alias @type]]`` links."""
    clean = strip_code_content(body)
    out: list[tuple[str, str]] = []
    for match in _WIKILINK_WITH_ALIAS_RE.finditer(clean):
        target = match.group(1).strip()
        alias = match.group(2)
        for tm in _AT_TYPE_RE.finditer(alias):
            out.append((target, tm.group(1)))
    return out


def build_inline_relationship_map(
    body: str,
    *,
    valid_types: frozenset[str] | None = VALID_REL_TYPES,
) -> dict[str, list[str]]:
    """Build ``{rel_type: [target_slug, ...]}`` from inline ``@type`` links in *body*."""
    rel_map: dict[str, list[str]] = {}
    for target, rtype in parse_inline_typed_wikilinks(body):
        if valid_types is not None and rtype not in valid_types:
            continue
        lst = rel_map.setdefault(rtype, [])
        if target not in lst:
            lst.append(target)
    return rel_map


def extract_frontmatter_relationships(
    frontmatter: Mapping[str, Any],
    *,
    valid_types: frozenset[str] = VALID_REL_TYPES,
    strict: bool = False,
) -> dict[str, list[str]]:
    """Extract ``{rel_type: [target_slug, ...]}`` from YAML frontmatter relationship keys.

    With ``strict=True``, matches ``penfield_import.py`` exactly (requires YAML list entries
    matching ``[[target]]``). With ``strict=False``, tolerates scalar/bare targets for repair.
    """
    rel_map: dict[str, list[str]] = {}
    for key, value in frontmatter.items():
        rkey = str(key).lower()
        if rkey not in valid_types:
            continue
        if strict and not isinstance(value, list):
            continue
        items = value if isinstance(value, list) else ([value] if isinstance(value, str) else [])
        for raw in items:
            if not isinstance(raw, str):
                continue
            s = raw.strip()
            if strict:
                m = _EXACT_WIKILINK_RE.match(s)
                if not m:
                    continue
                target = m.group(1).strip()
            else:
                m = _WIKILINK_ANY_RE.search(s)
                target = m.group(1).strip() if m else s
            if not target:
                continue
            lst = rel_map.setdefault(rkey, [])
            if target not in lst:
                lst.append(target)
    return rel_map


def extract_all_wikilink_targets(body: str) -> list[str]:
    """Return all unique ``[[target]]`` slugs referenced in non-code *body*."""
    clean = strip_code_content(body)
    seen: set[str] = set()
    out: list[str] = []
    for m in _WIKILINK_ANY_RE.finditer(clean):
        target = m.group(1).strip()
        if target and target not in seen:
            seen.add(target)
            out.append(target)
    return out


@dataclass
class VaultNote:
    """In-memory representation of a Markdown note in the canonical vault IR."""

    path: Path
    rel_path: str
    slug: str
    frontmatter: dict[str, Any]
    body: str
    has_frontmatter: bool = True
    parse_error: str | None = None
    id: str = ""
    title: str = ""
    memory_type: str = ""
    note_type: str = ""
    tags: list[str] = field(default_factory=list)
    relationships: dict[str, list[str]] = field(default_factory=dict)
    inline_relationships: dict[str, list[str]] = field(default_factory=dict)
    raw_inline_links: list[tuple[str, str]] = field(default_factory=list)

    @property
    def source(self) -> str:
        return str(self.frontmatter.get("source") or "")

    @property
    def is_meta_note(self) -> bool:
        return self.note_type in ("index", "report") or self.slug in ("INDEX", "GRAPH_REPORT")

    @property
    def is_ore_note(self) -> bool:
        """True for raw transcripts, standalone artifacts, and project docs (local vault only)."""
        raw_nt = self.frontmatter.get("note_type")
        nt = (
            raw_nt.strip().lower()
            if isinstance(raw_nt, str) and raw_nt.strip()
            else (self.memory_type or "").strip().lower()
        )
        if nt in ORE_NOTE_TYPES:
            return True
        rel_norm = self.rel_path.replace("\\", "/").lstrip("/").lower()
        return rel_norm.startswith(("conversations/", "artifacts/"))

    @property
    def is_recognized_ore(self) -> bool:
        """True ONLY for explicitly recognized Ore notes (never arbitrary unclassified .md)."""
        if self.parse_error or self.is_meta_note:
            return False
        rel_sha = self.frontmatter.get("liberate_rel_sha256")
        raw_type = self.frontmatter.get("type")
        eff_type = (
            raw_type
            if raw_type is not None
            else penfield_type_for(str(self.frontmatter.get("note_type") or ""))
        )
        cls, _ = classify_gold_eligibility(
            note_id=self.id,
            note_type=self.frontmatter.get("note_type"),
            memory_type=eff_type,
            body=self.body,
            metadata=self.frontmatter,
            title=self.title,
            expected_rel_sha=rel_sha if isinstance(rel_sha, str) else None,
        )
        return cls == "ore"

    def _substantive_body_lines(self) -> list[str]:
        """Return non-heading, non-metadata, non-relationship content lines."""
        rel_sha = self.frontmatter.get("liberate_rel_sha256")
        return substantive_body_lines(
            self.body, expected_rel_sha=rel_sha if isinstance(rel_sha, str) else None
        )

    @property
    def is_stub_or_error_note(self) -> bool:
        """True for parser error/drift stubs, trivial entity stubs, or placeholder projects."""
        raw_nt = self.frontmatter.get("note_type")
        nt = (
            raw_nt.strip().lower()
            if isinstance(raw_nt, str) and raw_nt.strip()
            else (self.note_type or "").strip().lower()
        )
        rel_sha = self.frontmatter.get("liberate_rel_sha256")
        return is_stub_or_error_content(
            self.id,
            nt,
            self.body,
            self.frontmatter,
            title=self.title,
            expected_rel_sha=rel_sha if isinstance(rel_sha, str) else None,
        )

    @property
    def is_penfield_gold(self) -> bool:
        """Strict positive allowlist: refined Tier-0 or extracted Gold notes eligible for Penfield.

        Requires:
        - Explicit non-empty frontmatter ``note_type`` in Gold allowlist (never fallback)
        - Valid writable Penfield ``type`` matching ``penfield_type_for(note_type)``
        - Non-empty substantive body (never empty-body title-only notes)
        - Not parse_error, not meta, not Ore, not stub/error
        """
        if self.parse_error or self.is_meta_note or self.is_ore_note:
            return False
        if self.frontmatter.get("protected_source_type"):
            return False
        rel_sha = self.frontmatter.get("liberate_rel_sha256")
        cls, _ = classify_gold_eligibility(
            note_id=self.id,
            note_type=self.frontmatter.get("note_type"),
            memory_type=self.frontmatter.get("type"),
            body=self.body,
            metadata=self.frontmatter,
            title=self.title,
            expected_rel_sha=rel_sha if isinstance(rel_sha, str) else None,
        )
        return cls == "gold"


def substantive_body_lines(
    body: str,
    *,
    expected_rel_sha: str | None = None,
) -> list[str]:
    """Return non-heading, non-metadata, non-relationship content lines."""
    clean = strip_relationships_section(body, expected_rel_sha=expected_rel_sha)
    out: list[str] = []
    for ln in clean.splitlines():
        s = ln.strip()
        if not s or _ANY_HEADING_RE.match(s) or s.startswith("**Source:**"):
            continue
        out.append(s)
    return out


def is_stub_or_error_content(
    note_id: str,
    note_type: str,
    body: str,
    metadata: Mapping[str, Any],
    *,
    title: str = "",
    expected_rel_sha: str | None = None,
) -> bool:
    """Shared stub/error/placeholder detector used by BOTH vault and direct ZIP push."""
    nid = (note_id or "").strip()
    if (
        nid.startswith(("parse-error::", "record-parse-error::"))
        or nid == "claude-native-memory-drift"
    ):
        return True
    nt = (note_type or "").strip().lower()
    if nt == "entity":
        substantive = substantive_body_lines(body, expected_rel_sha=expected_rel_sha)
        real_facts = []
        for ln in substantive:
            fact_txt = ln.lstrip("-*• ").strip()
            if effective_content_length(fact_txt) >= 8 and count_words(fact_txt) >= 2:
                real_facts.append(fact_txt)
        return not real_facts
    if nt == "project":
        if metadata.get("is_placeholder_stub") is True:
            return True
        substantive = substantive_body_lines(body, expected_rel_sha=expected_rel_sha)
        if not substantive:
            return True
        joined = "\n".join(substantive).strip().lower()
        eff_title = title.strip()
        if not eff_title:
            raw_t = metadata.get("title")
            if isinstance(raw_t, str) and raw_t.strip():
                eff_title = raw_t.strip()
            else:
                for ln in body.splitlines():
                    s = ln.strip()
                    if s.startswith("# "):
                        eff_title = s[2:].strip()
                        break
        candidates: set[str] = set()
        if eff_title:
            candidates.add(f"claude project: {eff_title}".lower())
        proj_name = metadata.get("project")
        if isinstance(proj_name, str) and proj_name.strip():
            candidates.add(f"claude project: {proj_name.strip()}".lower())
        if joined in candidates:
            return True
        # Reject ANY single-line "Claude project: ..." placeholder stub regardless of title/project.
        if len(substantive) == 1 and joined.startswith("claude project:"):
            return True
    return False


def classify_gold_eligibility(
    *,
    note_id: str,
    note_type: Any,
    memory_type: Any,
    body: str,
    metadata: Mapping[str, Any],
    title: str = "",
    vault_path: str = "",
    expected_rel_sha: str | None = None,
) -> tuple[str, str]:
    """Shared positive Gold/Ore/ineligible classifier for vault notes AND direct ZIP records.

    Returns ``('gold', nt)``, ``('ore', nt)``, or ``('ineligible', reason)``.
    Missing/non-string ``note_type`` is ALWAYS ineligible (even under raw opt-in).
    Validates note_type, memory_type consistency, and non-stub/substantive content BEFORE
    applying reserved-path (``conversations/``, ``artifacts/``) Ore classification.
    """
    if metadata.get("protected_source_type"):
        return "ineligible", "protected source note type"
    if not isinstance(note_type, str) or not note_type.strip():
        return "ineligible", "missing metadata.note_type"
    nt = note_type.strip().lower()
    if nt not in _GOLD_NOTE_TYPES and nt not in ORE_NOTE_TYPES:
        return "ineligible", f"disallowed note_type {nt!r}"
    if not isinstance(memory_type, str) or not memory_type.strip():
        return "ineligible", "missing memory_type"
    mt = memory_type.strip()
    if mt not in PENFIELD_WRITABLE_TYPES:
        return "ineligible", f"disallowed memory_type {mt!r}"
    expected_mt = penfield_type_for(nt)
    if mt != expected_mt:
        return (
            "ineligible",
            f"inconsistent memory_type {mt!r} for note_type {nt!r} (expected {expected_mt!r})",
        )
    if is_stub_or_error_content(
        note_id,
        nt,
        body,
        metadata,
        title=title,
        expected_rel_sha=expected_rel_sha,
    ):
        return "ineligible", f"stub or placeholder {nt!r} note"

    # Validate substantive body before path-based Ore downgrade.
    if nt in _GOLD_NOTE_TYPES:
        if not substantive_body_lines(body, expected_rel_sha=expected_rel_sha):
            return "ineligible", f"empty/heading-only body for Gold note_type {nt!r}"
    else:
        if not body.strip():
            return "ineligible", f"empty body for Ore note_type {nt!r}"

    # Canonicalize vault_path (resolving `.` and `..`, rejecting traversal out of vault root).
    raw_vp = (vault_path or "").replace("\\", "/").strip()
    if raw_vp:
        norm_vp = posixpath.normpath(raw_vp).lstrip("/")
        if norm_vp == ".." or norm_vp.startswith("../"):
            return "ineligible", f"unsafe vault_path {vault_path!r}"
        if norm_vp.lower().startswith(("conversations/", "artifacts/")):
            return "ore", f"ore vault_path {vault_path!r}"

    if nt in _GOLD_NOTE_TYPES:
        return "gold", nt
    return "ore", nt


def parse_dnr_value(raw: Any) -> tuple[bool, bool]:
    """Strictly parse a ``do_not_remember`` frontmatter/metadata value.

    Returns ``(is_dnr, is_malformed)``:
    - ``None`` (or absent) -> ``(False, False)``
    - ``True`` -> ``(True, False)``
    - ``False`` -> ``(False, False)``
    - Any other value (e.g. quoted ``"true"``, ``"yes"``, ``1``, strings, lists) ->
      ``(True, True)`` so callers fail closed while verifiers flag the error.
    """
    if raw is None:
        return False, False
    if raw is True:
        return True, False
    if raw is False:
        return False, False
    return True, True


def is_dnr_flagged(raw: Any) -> bool:
    """Return True if *raw* marks a record ``do_not_remember`` OR is malformed (fail closed)."""
    return parse_dnr_value(raw)[0]


def _extract_title(fm: Mapping[str, Any], body: str, fallback: str) -> str:
    fm_title = fm.get("title")
    if isinstance(fm_title, str) and fm_title.strip():
        return fm_title.strip()
    for line in body.splitlines():
        s = line.strip()
        if s.startswith("# "):
            return s[2:].strip()
    return fallback


def parse_note_file(path: Path, vault_root: Path) -> VaultNote:
    """Parse a single vault ``.md`` file into a :class:`VaultNote`."""
    rel = path.relative_to(vault_root).as_posix()
    slug = path.stem
    try:
        raw = path.read_text(encoding="utf-8")
        fm, body, has_fm = split_frontmatter(raw)
    except Exception as exc:  # noqa: BLE001
        return VaultNote(
            path=path,
            rel_path=rel,
            slug=slug,
            frontmatter={},
            body="",
            has_frontmatter=False,
            parse_error=str(exc),
            id=slug,
            title=slug,
        )

    fm_tags = fm.get("tags")
    if isinstance(fm_tags, list):
        tags = [str(t) for t in fm_tags]
    elif isinstance(fm_tags, str) and fm_tags.strip():
        tags = [fm_tags.strip()]
    else:
        tags = []

    raw_type = fm.get("type")
    mem_type = str(raw_type).strip() if isinstance(raw_type, str) and raw_type.strip() else ""
    raw_nt = fm.get("note_type")
    note_type = str(raw_nt).strip() if isinstance(raw_nt, str) and raw_nt.strip() else mem_type

    fm_rels = extract_frontmatter_relationships(fm)
    raw_inline = parse_inline_typed_wikilinks(body)
    inline_rels = build_inline_relationship_map(body)

    note_id = str(fm.get("id") or "").strip() or slug
    title = _extract_title(fm, body, slug)

    return VaultNote(
        path=path,
        rel_path=rel,
        slug=slug,
        frontmatter=fm,
        body=body,
        has_frontmatter=has_fm,
        id=note_id,
        title=title,
        memory_type=mem_type,
        note_type=note_type,
        tags=tags,
        relationships=fm_rels,
        inline_relationships=inline_rels,
        raw_inline_links=raw_inline,
    )


def read_vault(
    vault_dir: Path,
    *,
    skip_dirs: frozenset[str] | set[str] | None = None,
) -> list[VaultNote]:
    """Read and parse all ``.md`` notes in *vault_dir* in deterministic path order.

    Rejects symlinked vault roots and skips symlinked subdirectories/files.
    """
    root = Path(vault_dir)
    if root.is_symlink():
        raise ValueError(f"Refusing symlinked vault directory: {root}")
    if not root.exists() or not root.is_dir():
        return []
    skip = set(DEFAULT_SKIP_DIRS) if skip_dirs is None else set(skip_dirs)
    notes: list[VaultNote] = []
    for dirpath, dirs, filenames in os.walk(root, followlinks=False):
        current = Path(dirpath)
        dirs[:] = sorted(d for d in dirs if d not in skip and not (current / d).is_symlink())
        for name in sorted(filenames):
            if not name.lower().endswith(".md"):
                continue
            fp = current / name
            if fp.is_symlink() or not fp.is_file():
                continue
            notes.append(parse_note_file(fp, root))
    return notes


def normalize_relationships(
    relationships: Mapping[str, list[str]],
    *,
    self_slug: str | None = None,
) -> dict[str, list[str]]:
    """Filter to valid 24-type edges, strip self-loops, deduplicate, and sort deterministically."""
    clean: dict[str, list[str]] = {}
    for raw_rel, targets in relationships.items():
        rel = str(raw_rel).strip().lower()
        if rel not in VALID_REL_TYPES:
            continue
        deduped: list[str] = []
        seen: set[str] = set()
        for raw_target in targets:
            s = str(raw_target).strip()
            m = _WIKILINK_ANY_RE.search(s)
            slug = m.group(1).strip() if m else s
            if not slug or (self_slug and slug == self_slug) or slug in seen:
                continue
            seen.add(slug)
            deduped.append(slug)
        if deduped:
            clean[rel] = sorted(deduped)
    return dict(sorted(clean.items()))


_OPTIONAL_GENERATED_KEYS: frozenset[str] = frozenset(
    {
        "created",
        "updated",
        "model",
        "confidence",
        "entity_type",
        "conversations",
        "project",
        "project_uuid",
        "source_conversation",
    }
)


def render_frontmatter(
    metadata: Mapping[str, Any],
    relationships: Mapping[str, list[str]] | None = None,
    *,
    self_slug: str | None = None,
) -> str:
    """Render YAML frontmatter with valid Penfield ``type``, normalized tags, and quoted links.

    Preserves all custom/user-defined frontmatter keys verbatim (including False, 0, empty
    strings/lists, and nested structures) for strict round-trip interoperability.
    """
    base: dict[str, Any] = {}
    for k, v in metadata.items():
        ks = str(k)
        if ks.lower() in VALID_REL_TYPES:
            continue
        if ks in _OPTIONAL_GENERATED_KEYS and (v is None or v == ""):
            continue
        base[ks] = v

    note_type = str(base.get("note_type") or base.get("type") or "reference")
    base["type"] = penfield_type_for(str(base.get("type") or note_type))
    if "note_type" not in base:
        base["note_type"] = note_type
    if "tags" in base:
        raw_tags = base["tags"]
        if isinstance(raw_tags, list):
            base["tags"] = normalize_tags([str(t) for t in raw_tags])
        elif isinstance(raw_tags, str):
            base["tags"] = normalize_tags([raw_tags])
    else:
        base["tags"] = ["imported"]

    ordered: dict[str, Any] = {}
    priority = (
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
        "tags",
    )
    for k in priority:
        if k in base:
            ordered[k] = base[k]
    for k in sorted(base):
        if k not in ordered:
            ordered[k] = base[k]

    dumped = yaml.safe_dump(
        ordered,
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
    ).rstrip("\n")

    lines = ["---", dumped]
    clean_rels = normalize_relationships(relationships or {}, self_slug=self_slug)
    for rel, targets in clean_rels.items():
        lines.append(f"{rel}:")
        for slug in targets:
            # json.dumps produces a valid double-quoted YAML scalar escaping \, ", and newlines.
            quoted = json.dumps(f"[[{slug}]]", ensure_ascii=False)
            lines.append(f"  - {quoted}")
    lines.append("---")
    return "\n".join(lines)


_ANY_HEADING_RE = re.compile(r"^#{1,6}\s")


def render_relationships_section(
    relationships: Mapping[str, list[str]],
    title_map: Mapping[str, str] | None = None,
    *,
    self_slug: str | None = None,
) -> str:
    """Render clean pure-Markdown ``## Relationships`` using ``obsidian-wikilink-types``."""
    clean_rels = normalize_relationships(relationships, self_slug=self_slug)
    if not clean_rels:
        return ""
    lines = ["## Relationships", ""]
    for rel, targets in clean_rels.items():
        for slug in targets:
            raw_title = (title_map or {}).get(slug) or slug
            alias = sanitize_wikilink_alias(raw_title, fallback=slug)
            lines.append(f"- → [[{slug}|{alias} @{rel}]]")
    return "\n".join(lines)


def _rel_block_digest(rel_block: str) -> str:
    """Return 16-hex SHA256 digest of a generated ``## Relationships`` block, or ``none``."""
    stripped = (rel_block or "").strip()
    if not stripped:
        return "none"
    return hashlib.sha256(stripped.encode("utf-8")).hexdigest()[:16]


_LIBERATE_COMMENT_MARKER_RE = re.compile(r"<!--(\s*liberate:)", re.IGNORECASE)
_ALT_BRANCHES_START_ANY_RE = re.compile(
    r"^<!--\s*liberate:alternate-branches:start(?:\s+sha256=([0-9a-f]{16}))?\s*-->$",
    re.IGNORECASE,
)
_ALT_BRANCHES_END = "<!-- liberate:alternate-branches:end -->"


def escape_liberate_markers(text: str) -> str:
    """Escape ``<!-- liberate:`` inside imported content so only Liberate emits real markers."""
    if not text:
        return text
    return _LIBERATE_COMMENT_MARKER_RE.sub(r"&lt;!--\1", text)


def _alt_branches_digest(inner_text: str) -> str:
    stripped = inner_text.strip()
    if not stripped:
        return "none"
    return hashlib.sha256(stripped.encode("utf-8")).hexdigest()[:16]


def render_alternate_branches_section(inner_markdown: str) -> tuple[str, str]:
    """Wrap rendered alternate-branch Markdown in a hash-verified HTML comment marker.

    Returns ``(marked_block, digest16)``. If *inner_markdown* is empty, returns ``("", "none")``.
    """
    inner = inner_markdown.strip()
    if not inner:
        return "", "none"
    digest = _alt_branches_digest(inner)
    block = (
        f"<!-- liberate:alternate-branches:start sha256={digest} -->\n{inner}\n{_ALT_BRANCHES_END}"
    )
    return block, digest


def strip_alternate_branches_strict(
    body: str,
    *,
    expected_alt_sha: str | None = None,
) -> tuple[str, bool, bool]:
    """Unconditionally strip all Liberate alternate-branch marker blocks.

    Returns ``(cleaned_body, hash_mismatch, has_unclosed_or_missing)``:
    - Because imported content escapes ``<!-- liberate:`` to ``&lt;!-- liberate:``, any
      genuine ``<!-- liberate:alternate-branches:start ... -->`` line is Liberate-owned and
      ALWAYS stripped through its matching end marker EVEN IF inside an unclosed code block
      or edited by the user (causing a hash mismatch). The hash is used strictly to set
      ``hash_mismatch=True``, NEVER to fall back to sending rejected drafts downstream.
    - If a start marker has NO closing ``<!-- liberate:alternate-branches:end -->``, OR if
      ``expected_alt_sha`` is a non-empty digest in frontmatter yet NO start marker is found
      in *body*, sets ``has_unclosed_or_missing=True`` so callers fail closed (skip with warning).
    - NEVER strips by ``## Alternate Branches`` heading text alone.
    """
    exp = (
        expected_alt_sha.strip()
        if isinstance(expected_alt_sha, str) and expected_alt_sha.strip() not in ("", "none")
        else None
    )
    if not body:
        return "", False, exp is not None

    lines = body.split("\n")
    n = len(lines)

    out_lines: list[str] = []
    hash_mismatch = False
    found_any_start = False
    idx = 0
    while idx < n:
        m = _ALT_BRANCHES_START_ANY_RE.match(lines[idx].strip())
        if m is not None:
            found_any_start = True
            marker_sha = m.group(1)
            end_idx: int | None = None
            for j in range(idx + 1, n):
                if lines[j].strip().lower() == _ALT_BRANCHES_END:
                    end_idx = j
                    break
            if end_idx is None:
                return "\n".join(out_lines).rstrip(), hash_mismatch, True
            inner = "\n".join(lines[idx + 1 : end_idx]).strip()
            actual_sha = _alt_branches_digest(inner)
            if (exp is not None and (marker_sha != exp or actual_sha != exp)) or (
                marker_sha is not None and actual_sha != marker_sha
            ):
                hash_mismatch = True
            idx = end_idx + 1
            continue
        out_lines.append(lines[idx])
        idx += 1

    if exp is not None and not found_any_start:
        return "\n".join(out_lines).rstrip(), hash_mismatch, True

    return "\n".join(out_lines).rstrip(), hash_mismatch, False


def strip_alternate_branches_section(
    body: str,
    *,
    expected_alt_sha: str | None = None,
) -> str:
    """Strip Liberate alternate-branch marker blocks outside code fences."""
    cleaned, _mismatch, _unclosed = strip_alternate_branches_strict(
        body, expected_alt_sha=expected_alt_sha
    )
    return cleaned


def strip_relationships_section(
    body: str,
    *,
    expected_rel_sha: str | None = None,
) -> str:
    """Remove ONLY liberate-owned relationship blocks outside fenced code blocks.

    Ownership rules:
    - If ``expected_rel_sha == "none"`` (note was rendered by liberate with NO generated
      relationships section), preserve the entire body verbatim — any ``## Relationships``
      heading in the body is 100% original source/user text!
    - If ``expected_rel_sha`` is a 16-hex digest matching a generated ``## Relationships``
      section in *body*, strip ONLY that exact verified section (preserving any earlier
      source-text ``## Relationships`` sections verbatim).
    - Otherwise (legacy notes without ``liberate_rel_sha256`` or edited generated blocks):
      1. Strip matched legacy ``liberate:relationships:start``..``end`` blocks with generated lines.
      2. Strip markerless generated ``## Relationships`` sections (or leading generated bullet
         runs when user prose follows directly below).
    """
    if expected_rel_sha == "none":
        return body.rstrip()

    lines = body.split("\n")
    mask = _code_fence_line_mask(lines)

    # Fast exact-ownership path when liberate_rel_sha256 digest is recorded on the note.
    if isinstance(expected_rel_sha, str) and expected_rel_sha.strip():
        exp = expected_rel_sha.strip()
        if len(exp) == 16:
            # Search from the end so any trailing generated section matches first.
            rel_headings = [
                i
                for i, ln in enumerate(lines)
                if (not mask[i]) and ln.strip() == "## Relationships"
            ]
            for h_idx in reversed(rel_headings):
                sec_end = len(lines)
                for j in range(h_idx + 1, len(lines)):
                    if not mask[j] and _ANY_HEADING_RE.match(lines[j].strip()):
                        sec_end = j
                        break
                # Check full section first, then leading contiguous generated-bullet sub-block
                full_candidate = "\n".join(lines[h_idx:sec_end]).strip()
                if _rel_block_digest(full_candidate) == exp:
                    kept = lines[:h_idx] + lines[sec_end:]
                    return "\n".join(kept).rstrip()
                cursor = h_idx + 1
                last_gen = h_idx
                gen_cnt = 0
                while cursor < sec_end:
                    s = lines[cursor].strip()
                    if not s:
                        cursor += 1
                        continue
                    if (not mask[cursor]) and _GENERATED_REL_LINE_RE.match(s):
                        gen_cnt += 1
                        last_gen = cursor
                        cursor += 1
                        continue
                    break
                if gen_cnt > 0:
                    sub_candidate = "\n".join(lines[h_idx : last_gen + 1]).strip()
                    if _rel_block_digest(sub_candidate) == exp:
                        resume = last_gen + 1
                        while resume < sec_end and not lines[resume].strip():
                            resume += 1
                        kept = lines[:h_idx] + lines[resume:]
                        return "\n".join(kept).rstrip()
        # Recorded ownership digest did NOT match any section (e.g., generated block was
        # manually removed while an original source `## Relationships` section remains).
        # Preserve ambiguous content verbatim instead of falling back to heuristic stripping!
        return body.rstrip()

    # Pass 1: backwards-compatible removal of legacy delimited blocks.
    out_lines: list[str] = []
    idx = 0
    total = len(lines)
    while idx < total:
        line = lines[idx]
        if not mask[idx] and line.strip() == REL_BLOCK_START:
            end_idx: int | None = None
            for j in range(idx + 1, total):
                if not mask[j] and lines[j].strip() == REL_BLOCK_START:
                    break
                if not mask[j] and lines[j].strip() == REL_BLOCK_END:
                    end_idx = j
                    break
            if end_idx is not None:
                interior_ok = True
                for k in range(idx + 1, end_idx):
                    stripped_k = lines[k].strip()
                    if not stripped_k:
                        continue
                    if mask[k] or (
                        stripped_k != "## Relationships"
                        and not _GENERATED_REL_LINE_RE.match(stripped_k)
                    ):
                        interior_ok = False
                        break
                if interior_ok:
                    idx = end_idx + 1
                    continue
        out_lines.append(line)
        idx += 1

    # Pass 2 (legacy notes without liberate_rel_sha256 ONLY): remove ONLY a TERMINAL
    # pure generated-bullets-only `## Relationships` section (NO subsequent heading follows it
    # and ZERO non-generated prose appears before EOF). Preserve any intermediate section verbatim!
    mask2 = _code_fence_line_mask(out_lines)
    strip_from: int | None = None
    n2 = len(out_lines)
    for i2 in range(n2 - 1, -1, -1):
        if not mask2[i2] and out_lines[i2].strip() == "## Relationships":
            has_following_heading = any(
                (not mask2[j]) and _ANY_HEADING_RE.match(out_lines[j].strip())
                for j in range(i2 + 1, n2)
            )
            if has_following_heading:
                break
            generated_count = 0
            has_non_generated_prose = False
            for cursor in range(i2 + 1, n2):
                ln_s = out_lines[cursor].strip()
                if not ln_s:
                    continue
                if (not mask2[cursor]) and _GENERATED_REL_LINE_RE.match(ln_s):
                    generated_count += 1
                else:
                    has_non_generated_prose = True
                    break
            if generated_count > 0 and not has_non_generated_prose:
                strip_from = i2
            break

    if strip_from is not None:
        return "\n".join(out_lines[:strip_from]).rstrip()

    return "\n".join(out_lines).rstrip()


def render_note(
    metadata: Mapping[str, Any],
    body: str,
    relationships: Mapping[str, list[str]] | None = None,
    title_map: Mapping[str, str] | None = None,
    *,
    self_slug: str | None = None,
    strip_existing_relationships: bool = True,
    record_rel_digest: bool = False,
    only_missing_inline: bool = False,
) -> str:
    """Render a complete dual-write Obsidian + Penfield Markdown note."""
    clean_rels = normalize_relationships(relationships or {}, self_slug=self_slug)
    out_meta = dict(metadata)
    prev_rel_sha = out_meta.get("liberate_rel_sha256")
    clean_body = (
        strip_relationships_section(
            body,
            expected_rel_sha=prev_rel_sha if isinstance(prev_rel_sha, str) else None,
        ).strip("\n")
        if strip_existing_relationships
        else body.strip("\n")
    )
    if only_missing_inline and clean_rels:
        existing_inline = build_inline_relationship_map(clean_body)
        rel_for_section: dict[str, list[str]] = {}
        for rtype, targets in clean_rels.items():
            already = set(existing_inline.get(rtype, []))
            missing = [t for t in targets if t not in already]
            if missing:
                rel_for_section[rtype] = missing
        rel_block = render_relationships_section(rel_for_section, title_map, self_slug=self_slug)
    else:
        rel_block = render_relationships_section(clean_rels, title_map, self_slug=self_slug)
    if record_rel_digest or "liberate_body_sha256" in out_meta or "liberate_rel_sha256" in out_meta:
        out_meta["liberate_rel_sha256"] = _rel_block_digest(rel_block)
    fm = render_frontmatter(out_meta, clean_rels, self_slug=self_slug)

    parts = [fm, ""]
    if clean_body:
        parts.append(clean_body)
    if rel_block:
        if clean_body:
            parts.append("")
        parts.append(rel_block)
    return "\n".join(parts).rstrip("\n") + "\n"


def write_text_if_changed(path: Path, content: str) -> bool:
    """Write UTF-8 text atomically (LF newlines) only if *path* does not exist or changed."""
    if path.is_symlink():
        raise ValueError(f"Refusing to write to symlink path: {path}")
    normalized = content.replace("\r\n", "\n").replace("\r", "\n")
    if path.exists():
        try:
            existing_raw = path.read_bytes().decode("utf-8")
            if existing_raw == normalized:
                return False
        except (OSError, UnicodeDecodeError):
            pass
    atomic_write_text(path, normalized)
    return True
