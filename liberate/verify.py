"""Deterministic, zero-LLM vault verifier and auto-repairer (Vault-as-IR).

Validates every Markdown note in a vault against:
1. Valid YAML frontmatter
2. Valid writable Penfield ``type:`` (never protected or non-Penfield types)
3. Normalized tags capped at <= 10 (each 1-50 chars)
4. Exact frontmatter <-> inline ``@type`` parity per ``obsidian-wikilink-types``
5. Standard 24-type relationship vocabulary compliance
6. Broken wikilink detection, self-relationship checks, duplicate IDs/edges

With ``fix=True``, deterministically repairs frontmatter types, tags, self-loops,
duplicate edges, and bidirectional frontmatter<->inline ``## Relationships`` parity.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .output.report import write_vault_reports
from .schema import (
    MAX_TAG_LEN,
    MAX_TAGS,
    PENFIELD_PROTECTED_TYPES,
    PENFIELD_WRITABLE_TYPES,
    VALID_REL_TYPES,
    normalize_tag,
    normalize_tags,
    penfield_type_for,
)
from .vault_io import (
    _EXACT_WIKILINK_RE,
    VaultNote,
    normalize_relationships,
    parse_dnr_value,
    read_vault,
    render_note,
    write_text_if_changed,
)


@dataclass
class VerifyIssue:
    path: str
    code: str
    message: str
    severity: str = "error"  # "error" | "warning"
    fixed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "fixed": self.fixed,
        }


@dataclass
class VerifyReport:
    vault_dir: str
    notes_checked: int = 0
    files_repaired: int = 0
    issues: list[VerifyIssue] = field(default_factory=list)

    @property
    def errors(self) -> list[VerifyIssue]:
        return [i for i in self.issues if i.severity == "error" and not i.fixed]

    @property
    def warnings(self) -> list[VerifyIssue]:
        return [i for i in self.issues if i.severity == "warning" and not i.fixed]

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "vault_dir": self.vault_dir,
            "notes_checked": self.notes_checked,
            "files_repaired": self.files_repaired,
            "ok": self.ok,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "issues": [i.to_dict() for i in self.issues],
        }


def _check_note(
    note: VaultNote,
    known_slugs: set[str],
    known_slugs_lower: dict[str, str],
    seen_ids: dict[str, str],
) -> list[VerifyIssue]:
    issues: list[VerifyIssue] = []
    rel = note.rel_path

    if note.parse_error:
        issues.append(VerifyIssue(rel, "YAML_INVALID", f"Failed to parse YAML: {note.parse_error}"))
        return issues

    if not note.has_frontmatter:
        issues.append(VerifyIssue(rel, "MISSING_FRONTMATTER", "Note has no YAML frontmatter"))

    # 1. Valid writable Penfield `type:` & required VAULT-SCHEMA frontmatter fields
    raw_type = note.frontmatter.get("type")
    if not isinstance(raw_type, str) or raw_type not in PENFIELD_WRITABLE_TYPES:
        issues.append(
            VerifyIssue(
                rel,
                "INVALID_TYPE",
                f"Invalid or missing Penfield type {raw_type!r}; "
                f"must be one of {sorted(PENFIELD_WRITABLE_TYPES)}",
            )
        )

    raw_id = note.frontmatter.get("id")
    if not isinstance(raw_id, str) or not raw_id.strip():
        issues.append(
            VerifyIssue(rel, "MISSING_ID", "Required frontmatter field 'id' is missing or empty")
        )

    raw_title = note.frontmatter.get("title")
    if not isinstance(raw_title, str) or not raw_title.strip():
        issues.append(
            VerifyIssue(
                rel, "MISSING_TITLE", "Required frontmatter field 'title' is missing or empty"
            )
        )

    raw_nt = note.frontmatter.get("note_type")
    if raw_nt is not None and not isinstance(raw_nt, str):
        issues.append(
            VerifyIssue(
                rel,
                "MISSING_NOTE_TYPE",
                f"Frontmatter field 'note_type' must be a non-empty string "
                f"(got {type(raw_nt).__name__})",
                severity="error",
            )
        )
    elif not isinstance(raw_nt, str) or not raw_nt.strip():
        issues.append(
            VerifyIssue(
                rel,
                "MISSING_NOTE_TYPE",
                "Frontmatter field 'note_type' is missing or empty",
                severity="warning",
            )
        )

    # 1b. Strict boolean validation for do_not_remember (reject quoted "true", ints, etc.)
    _, dnr_malformed = parse_dnr_value(note.frontmatter.get("do_not_remember"))
    if dnr_malformed:
        issues.append(
            VerifyIssue(
                rel,
                "INVALID_DNR",
                "Frontmatter field 'do_not_remember' must be a YAML boolean (true/false), "
                f"got {note.frontmatter.get('do_not_remember')!r}",
                severity="error",
            )
        )

    # 2. Tags present (non-empty list of normalized strings), <= 10, 1-50 chars
    raw_tags = note.frontmatter.get("tags")
    if raw_tags is None:
        issues.append(
            VerifyIssue(rel, "MISSING_TAGS", "Required frontmatter field 'tags' is missing")
        )
    else:
        if not isinstance(raw_tags, list):
            issues.append(VerifyIssue(rel, "INVALID_TAGS", "tags must be a YAML list"))
        else:
            if len(raw_tags) == 0:
                issues.append(
                    VerifyIssue(
                        rel, "MISSING_TAGS", "Frontmatter field 'tags' must be a non-empty list"
                    )
                )
            if len(raw_tags) > MAX_TAGS:
                issues.append(
                    VerifyIssue(rel, "TOO_MANY_TAGS", f"Has {len(raw_tags)} tags (max {MAX_TAGS})")
                )
            for t in raw_tags:
                if not isinstance(t, str):
                    issues.append(
                        VerifyIssue(
                            rel,
                            "UNNORMALIZED_TAG",
                            f"Tag {t!r} must be a normalized string",
                        )
                    )
                    continue
                norm = normalize_tag(t)
                if not norm or len(norm) > MAX_TAG_LEN or t != norm:
                    issues.append(
                        VerifyIssue(
                            rel,
                            "UNNORMALIZED_TAG",
                            f"Tag {t!r} is not normalized (expected {norm!r})",
                        )
                    )

    # 3. Duplicate stable IDs
    nid = str(note.frontmatter.get("id") or "").strip()
    if nid:
        if nid in seen_ids:
            issues.append(
                VerifyIssue(
                    rel,
                    "DUPLICATE_ID",
                    f"Duplicate id {nid!r} (also in {seen_ids[nid]})",
                    severity="warning",
                )
            )
        else:
            seen_ids[nid] = rel

    # 4. Relationship vocabulary, canonical YAML list format, duplicates, self-loops
    for key, val in note.frontmatter.items():
        if str(key).lower() not in VALID_REL_TYPES:
            continue
        if not isinstance(val, list):
            issues.append(
                VerifyIssue(
                    rel,
                    "NONCANONICAL_REL_FORMAT",
                    f"Frontmatter relationship {key!r} must be a YAML list of [[target]] links",
                )
            )
            continue
        seen_targets: set[str] = set()
        for item in val:
            if not isinstance(item, str) or not _EXACT_WIKILINK_RE.match(item.strip()):
                issues.append(
                    VerifyIssue(
                        rel,
                        "NONCANONICAL_REL_FORMAT",
                        f"Frontmatter {key!r} item {item!r} must be a '[[target]]' string",
                    )
                )
            s = str(item).strip()
            inner = s[2:-2].split("|", 1)[0].strip() if "[[" in s and "]]" in s else s
            if inner == note.slug:
                issues.append(
                    VerifyIssue(rel, "SELF_RELATIONSHIP", f"Self-relationship on {key}: {s}")
                )
            if inner in seen_targets:
                issues.append(
                    VerifyIssue(
                        rel, "DUPLICATE_EDGE", f"Duplicate frontmatter edge {key} -> {inner}"
                    )
                )
            seen_targets.add(inner)

    for target, rtype in note.raw_inline_links:
        if rtype not in VALID_REL_TYPES:
            issues.append(
                VerifyIssue(
                    rel,
                    "NON_VOCAB_AT_TOKEN",
                    f"Inline @{rtype} -> [[{target}]] is outside the 24-type vocabulary "
                    "(ignored by obsidian-wikilink-types)",
                    severity="warning",
                )
            )
        if target == note.slug:
            issues.append(
                VerifyIssue(
                    rel,
                    "SELF_RELATIONSHIP",
                    f"Inline self-relationship @{rtype} -> [[{target}]]",
                )
            )

    # 5. Exact Frontmatter <-> Inline @type parity (obsidian-wikilink-types contract)
    all_rel_keys = set(note.relationships) | set(note.inline_relationships)
    for rtype in sorted(all_rel_keys):
        fm_set = set(note.relationships.get(rtype, []))
        in_set = set(note.inline_relationships.get(rtype, []))
        for missing_inline in sorted(fm_set - in_set):
            issues.append(
                VerifyIssue(
                    rel,
                    "PARITY_MISSING_INLINE",
                    f"Frontmatter has {rtype}: [[{missing_inline}]] missing from body "
                    "(obsidian-wikilink-types would delete it on save)",
                )
            )
        for missing_fm in sorted(in_set - fm_set):
            issues.append(
                VerifyIssue(
                    rel,
                    "PARITY_MISSING_FRONTMATTER",
                    f"Body has @{rtype} -> [[{missing_fm}]] missing from YAML frontmatter",
                )
            )

    # 6. Broken relationship wikilinks (preserve optional #anchor / ^block suffixes)
    for rtype, targets in sorted(note.relationships.items()):
        for target in targets:
            base_target = target.split("#", 1)[0].strip()
            if base_target not in known_slugs:
                if base_target.lower() in known_slugs_lower:
                    issues.append(
                        VerifyIssue(
                            rel,
                            "WIKILINK_CASE_MISMATCH",
                            f"Target [[{target}]] ({rtype}) differs in case from "
                            f"[[{known_slugs_lower[base_target.lower()]}]]",
                        )
                    )
                else:
                    issues.append(
                        VerifyIssue(
                            rel,
                            "BROKEN_WIKILINK",
                            f"Target [[{target}]] ({rtype}) does not match any note in vault",
                        )
                    )

    return issues


def _repair_note(
    note: VaultNote,
    title_map: dict[str, str],
    known_slugs_lower: dict[str, str],
) -> bool:
    """Deterministically repair frontmatter type, tags, self-loops, duplicates, and parity.

    Never manufactures Gold eligibility for protected or unclassified notes:
    - Protected Penfield types (``identity_core``, ``personality_trait``, ``checkpoint``) are
      downgraded to ``note_type: local_note`` + ``type: reference`` with ``protected_source_type``
      recorded so they stay strictly Gold-ineligible.
    - Missing/non-string ``note_type`` ALWAYS defaults to ``local_note`` (never inferred from
      ``type:`` such as ``decision`` or ``project`` during automatic repair).
    """
    if note.parse_error:
        return False

    fm = dict(note.frontmatter)
    raw_type_val = fm.get("type")
    raw_type = raw_type_val.strip() if isinstance(raw_type_val, str) else ""
    raw_nt_val = fm.get("note_type")
    raw_nt = raw_nt_val.strip() if isinstance(raw_nt_val, str) else ""

    if raw_type.lower() in PENFIELD_PROTECTED_TYPES:
        fm["protected_source_type"] = str(fm.get("protected_source_type") or raw_type.lower())
        fm["note_type"] = "local_note"
        fm["type"] = "reference"
    else:
        if not raw_nt:
            raw_nt = "local_note"
        fm["note_type"] = raw_nt
        if raw_type in PENFIELD_WRITABLE_TYPES:
            fm["type"] = raw_type
        else:
            fm["type"] = penfield_type_for(raw_nt, fallback="reference")

    raw_id_val = fm.get("id")
    if not isinstance(raw_id_val, str) or not raw_id_val.strip():
        coerced_id = str(raw_id_val).strip() if raw_id_val is not None else ""
        fm["id"] = coerced_id or note.slug
    raw_title_val = fm.get("title")
    if not isinstance(raw_title_val, str) or not raw_title_val.strip():
        coerced_title = str(raw_title_val).strip() if raw_title_val is not None else ""
        fm["title"] = coerced_title or note.title

    raw_tags = fm.get("tags")
    if isinstance(raw_tags, list):
        fm["tags"] = normalize_tags([str(t) for t in raw_tags]) or ["imported"]
    elif isinstance(raw_tags, str):
        fm["tags"] = normalize_tags([raw_tags]) or ["imported"]
    else:
        fm["tags"] = ["imported"]

    # Union valid frontmatter + inline relationships, fixing case mismatches & dropping self-loops.
    merged_rels: dict[str, list[str]] = {}
    for source_map in (note.relationships, note.inline_relationships):
        for rtype, targets in source_map.items():
            if rtype not in VALID_REL_TYPES:
                continue
            for t in targets:
                if "#" in t:
                    base_t, frag = t.split("#", 1)
                    canonical_base = known_slugs_lower.get(base_t.strip().lower(), base_t.strip())
                    canonical = f"{canonical_base}#{frag}"
                else:
                    canonical_base = known_slugs_lower.get(t.lower(), t)
                    canonical = canonical_base
                if canonical_base == note.slug:
                    continue
                merged_rels.setdefault(rtype, []).append(canonical)
    clean_rels = normalize_relationships(merged_rels, self_slug=note.slug)

    rendered = render_note(
        fm,
        note.body,
        clean_rels,
        title_map=title_map,
        self_slug=note.slug,
        only_missing_inline=True,
    )
    return write_text_if_changed(note.path, rendered)


_REPAIRABLE_CODES: frozenset[str] = frozenset(
    {
        "MISSING_FRONTMATTER",
        "MISSING_ID",
        "MISSING_TITLE",
        "MISSING_NOTE_TYPE",
        "MISSING_TAGS",
        "INVALID_TYPE",
        "INVALID_TAGS",
        "TOO_MANY_TAGS",
        "UNNORMALIZED_TAG",
        "NONCANONICAL_REL_FORMAT",
        "SELF_RELATIONSHIP",
        "DUPLICATE_EDGE",
        "PARITY_MISSING_INLINE",
        "PARITY_MISSING_FRONTMATTER",
        "WIKILINK_CASE_MISMATCH",
    }
)


def verify_vault(
    vault_dir: Path,
    *,
    fix: bool = False,
    rebuild_reports: bool = False,
) -> VerifyReport:
    """Verify (and optionally repair) all notes in *vault_dir*.

    Strict round-trip guarantee: notes that already pass verification are never rewritten,
    preserving exact user formatting, comments, and custom frontmatter verbatim.
    """
    root = Path(vault_dir)
    report = VerifyReport(vault_dir=str(root))
    notes = read_vault(root)
    report.notes_checked = len(notes)

    known_slugs = {n.slug for n in notes}
    known_slugs_lower = {n.slug.lower(): n.slug for n in notes}
    title_map = {n.slug: n.title for n in notes}

    if fix:
        pre_seen_ids: dict[str, str] = {}
        for note in notes:
            note_issues = _check_note(note, known_slugs, known_slugs_lower, pre_seen_ids)
            if any(i.code in _REPAIRABLE_CODES for i in note_issues):
                if _repair_note(note, title_map, known_slugs_lower):
                    report.files_repaired += 1
        if rebuild_reports:
            write_vault_reports(root)
        # Re-read after repair so reported issues reflect the exact post-fix state.
        notes = read_vault(root)
        report.notes_checked = len(notes)
        known_slugs = {n.slug for n in notes}
        known_slugs_lower = {n.slug.lower(): n.slug for n in notes}
    elif rebuild_reports:
        write_vault_reports(root)

    seen_ids: dict[str, str] = {}
    slug_to_paths: dict[str, list[str]] = {}
    for note in notes:
        slug_to_paths.setdefault(note.slug.lower(), []).append(note.rel_path)
        report.issues.extend(_check_note(note, known_slugs, known_slugs_lower, seen_ids))

    for slug_lower, paths in sorted(slug_to_paths.items()):
        if len(paths) > 1:
            joined = ", ".join(paths)
            for p in paths:
                report.issues.append(
                    VerifyIssue(
                        p,
                        "DUPLICATE_SLUG",
                        f"Duplicate note stem {slug_lower!r} across vault paths ({joined}); "
                        "flat wikilink resolution is ambiguous",
                    )
                )

    if report.ok:
        _mark_staging_verify_done(root)

    return report


def _mark_staging_verify_done(vault_dir: Path) -> None:
    """If a sibling ``../staging/progress.json`` exists, mark ``verify_status`` as ``done``."""
    progress_path = Path(vault_dir).resolve().parent / "staging" / "progress.json"
    if not progress_path.is_file() or progress_path.is_symlink():
        return
    try:
        data = json.loads(progress_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    if not isinstance(data, dict):
        return
    if data.get("verify_status") != "done":
        data["verify_status"] = "done"
        write_text_if_changed(progress_path, json.dumps(data, indent=2) + "\n")
