"""Build a deterministic Penfield ``1.0.0`` ZIP bundle (``penfield-bundle.zip``) from a vault.

Strictly conforms to ``penfield-import v2.0.1``'s ``schema_version: "1.0.0"`` contract:
- ``manifest.json`` (schema_version "1.0.0", source_tenant_id, exact section counts)
- ``memories.jsonl`` (1-10,000 char content, writable memory_type, <=10 normalized tags,
  ``allow_nan=False``, no ``__`` sentinel IDs)
- ``relationships.jsonl`` (no self-loops, valid 24-type vocabulary, DIRECTED, no ambiguous
  duplicate-slug rewiring)
- ``contexts.jsonl`` (empty)
- ``artifacts.jsonl`` + ``artifacts/<path>`` blobs (for oversized notes >10K chars, <=1MiB,
  exact size_bytes + sha256, omitting content_type, explicit truncation notice if >1MiB)
- ``documents.jsonl`` (empty)

Streams JSONL records directly into a deterministic ``0600`` ZIP archive via ``mkstemp`` atomic
writes. Zero third-party dependencies (stdlib + PyYAML via vault_io).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

from .. import __version__
from ..schema import (
    MAX_ARTIFACT_BYTES,
    MAX_MEMORY_CHARS,
    TRUNCATE_TARGET,
    VALID_REL_TYPES,
    is_valid_artifact_path,
    normalize_tags,
    penfield_type_for,
    slugify,
)
from ..util import ensure_private_dir, reject_symlink_path
from ..vault_io import (
    VaultNote,
    classify_gold_eligibility,
    is_dnr_flagged,
    read_vault,
    strip_alternate_branches_strict,
    strip_relationships_section,
)

_UUID_RE = re.compile(r"^[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}$")
_SAFE_ART_SEG_RE = re.compile(r"[^a-zA-Z0-9\-_.]")
_ARTIFACT_TRUNC_NOTICE = "\n\n*[Artifact truncated at 1 MiB Penfield artifact limit.]*\n"
_FIXED_ZIP_DATE = (2026, 1, 1, 0, 0, 0)
_MAX_ZIP_RECORD_BYTES = 16 * 1024 * 1024


def _zip_info(name: str) -> zipfile.ZipInfo:
    """Create a deterministic ``ZipInfo`` with fixed timestamp and owner-only permissions."""
    zi = zipfile.ZipInfo(filename=name, date_time=_FIXED_ZIP_DATE)
    zi.compress_type = zipfile.ZIP_DEFLATED
    zi.create_system = 3
    zi.external_attr = 0o600 << 16
    return zi


@dataclass
class BundleStats:
    zip_path: Path
    memories: int = 0
    relationships: int = 0
    artifacts: int = 0
    truncated_artifacts: int = 0
    ambiguous_slugs: int = 0
    skipped: int = 0
    skipped_ore: int = 0
    skipped_dnr: int = 0
    skipped_stubs: int = 0
    skipped_meta: int = 0
    skipped_ineligible: int = 0


def _clamp01(value: Any, default: float | None) -> float | None:
    if value is None or isinstance(value, bool):
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    return round(max(0.0, min(1.0, num)), 4)


def _smart_truncate(content: str, limit: int = TRUNCATE_TARGET, artifact_path: str = "") -> str:
    if len(content) <= MAX_MEMORY_CHARS:
        return content
    notice = (
        f"\n\n*[Content truncated. Full document: {artifact_path}]*"
        if artifact_path
        else "\n\n*[Content truncated.]*"
    )
    budget = min(limit, MAX_MEMORY_CHARS) - len(notice)
    region = content[:budget]
    heading_pos = region.rfind("\n## ")
    if heading_pos > budget * 0.5:
        return content[:heading_pos].rstrip() + notice
    para_pos = region.rfind("\n\n")
    if para_pos > budget * 0.5:
        return content[:para_pos].rstrip() + notice
    return content[:budget].rstrip() + notice


def _safe_artifact_path(
    rel_path: str,
    used_paths: set[str],
    *,
    opaque: bool = False,
) -> str:
    digest = hashlib.sha256(rel_path.encode("utf-8")).hexdigest()[:16]
    if opaque:
        base_path = f"/liberate/art-{digest}.md"
    else:
        parts = [p for p in rel_path.replace("\\", "/").split("/") if p and p not in (".", "..")]
        safe_parts = []
        for seg in parts:
            cleaned = _SAFE_ART_SEG_RE.sub("-", seg).strip("-")
            if not cleaned:
                cleaned = slugify(seg)
            safe_parts.append(cleaned)
        if not safe_parts:
            safe_parts = ["note.md"]
        base_path = "/liberate/" + "/".join(safe_parts)
        if not is_valid_artifact_path(base_path) or len(base_path.encode("utf-8")) > 1024:
            base_path = f"/liberate/art-{digest}.md"

    candidate = base_path
    n = 2
    parent, slash, basename = base_path.rpartition("/")
    if "." in basename and not basename.startswith("."):
        b_stem, b_ext = basename.rsplit(".", 1)
    else:
        b_stem, b_ext = basename, ""
    while candidate in used_paths:
        suffixed = f"{b_stem}-{n}.{b_ext}" if b_ext else f"{b_stem}-{n}"
        candidate = f"{parent}{slash}{suffixed}"
        if not is_valid_artifact_path(candidate) or len(candidate.encode("utf-8")) > 1024:
            candidate = f"/liberate/art-{digest}-{n}.md"
        n += 1
    used_paths.add(candidate)
    return candidate


def _json_safe_value(val: Any) -> Any:
    """Recursively sanitize YAML metadata values into strict RFC-8259 JSON (no NaN/Inf/NUL)."""
    if val is None or isinstance(val, (bool, int)):
        return val
    if isinstance(val, str):
        return val.replace("\x00", "")
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, (datetime, date)):
        return val.isoformat()
    if isinstance(val, (set, frozenset)):
        converted = [_json_safe_value(v) for v in val]
        return sorted(
            converted,
            key=lambda x: json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False),
        )
    if isinstance(val, list):
        return [_json_safe_value(v) for v in val]
    if isinstance(val, dict):
        return {str(k).replace("\x00", ""): _json_safe_value(v) for k, v in val.items()}
    return str(val).replace("\x00", "")


def _strip_wikilink_brackets(val: Any) -> Any:
    if isinstance(val, str):
        s = val.strip()
        if s.startswith("[[") and s.endswith("]]"):
            return s[2:-2].split("|", 1)[0].strip()
    return val


def _json_safe_metadata(
    note: VaultNote,
    *,
    override_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    raw_slug = note.slug.replace("\x00", "")
    raw_rel = note.rel_path.replace("\x00", "")

    if override_meta is not None:
        meta = dict(override_meta)
        meta["slug"] = raw_slug
        meta["vault_path"] = raw_rel
        return meta

    meta = {
        "slug": raw_slug,
        "vault_path": raw_rel,
        "note_type": (note.note_type or note.memory_type or "reference").replace("\x00", ""),
    }
    skip = {
        "id",
        "type",
        "tags",
        "importance",
        "confidence",
        "artifact_path",
        "liberate_body_sha256",
        "liberate_rel_sha256",
        "liberate_alt_branches_sha256",
    }
    for key, val in note.frontmatter.items():
        ks = str(key).replace("\x00", "")
        if not ks or ks in skip or ks.lower() in VALID_REL_TYPES or ks in meta:
            continue
        if ks == "source_conversation":
            meta[ks] = _json_safe_value(_strip_wikilink_brackets(val))
        else:
            meta[ks] = _json_safe_value(val)
    return meta


def _cap_artifact_bytes(full_content: str) -> tuple[bytes, bool]:
    raw_bytes = full_content.encode("utf-8")
    if len(raw_bytes) <= MAX_ARTIFACT_BYTES:
        return raw_bytes, False
    notice_bytes = _ARTIFACT_TRUNC_NOTICE.encode("utf-8")
    budget = MAX_ARTIFACT_BYTES - len(notice_bytes)
    clipped = raw_bytes[:budget].decode("utf-8", "ignore").encode("utf-8")
    return clipped + notice_bytes, True


def build_bundle(
    vault_dir: Path,
    zip_path: Path,
    *,
    source_tenant_id: str = "penfield-liberate",
    include_meta_notes: bool = False,
    include_raw: bool = False,
    include_raw_conversations: bool | None = None,
    skip_if_empty: bool = False,
    restrict_ids: set[str] | None = None,
    restrict_paths: set[str] | None = None,
    content_overrides: dict[str, Any] | None = None,
) -> BundleStats:
    """Build a deterministic Penfield ``1.0.0`` ZIP archive from *vault_dir* at *zip_path*.

    Gold-only by default (``include_raw=False``): raw transcripts, standalone artifacts,
    project docs, meta notes, unclassified local notes, and empty/error stubs are excluded
    BEFORE slug disambiguation so excluded slugs never poison Gold<->Gold relationship resolution.

    Notes marked ``do_not_remember: true`` (and descendants belonging to DNR parent
    conversations) are ALWAYS excluded (even when ``include_raw=True``).

    If *restrict_paths* is provided, only notes whose relative vault path is in *restrict_paths*
    are included (source-isolated delivery). Else if *restrict_ids* is provided, only notes whose
    frontmatter ``id`` is in *restrict_ids* are included.
    """
    eff_include_raw = include_raw or bool(include_raw_conversations)
    root = Path(vault_dir)
    out_zip = Path(zip_path)
    reject_symlink_path(out_zip, check_all_ancestors=True)

    notes = sorted(read_vault(root), key=lambda n: (n.rel_path, n.id))
    stats = BundleStats(zip_path=out_zip)

    # Pre-collect DNR notes so ALL derived descendants (artifacts, harvested memories,
    # extracted items, entities) inherit DNR exclusion!
    dnr_conv_slugs: set[str] = set()
    dnr_src_ids: set[tuple[str, str]] = set()
    dnr_bare_ids: set[str] = set()
    for n in notes:
        if not n.parse_error and is_dnr_flagged(n.frontmatter.get("do_not_remember")):
            dnr_conv_slugs.add(n.slug.lower())
            if n.source:
                dnr_src_ids.add((n.source, n.id))
            else:
                dnr_bare_ids.add(n.id)

    def _ref_matches_dnr(ref: Any, note_source: str) -> bool:
        clean = _strip_wikilink_brackets(ref)
        if not isinstance(clean, str):
            return False
        s = clean.strip()
        if not s:
            return False
        if s.lower() in dnr_conv_slugs:
            return True
        if "::" in s:
            src_part, _, cid_part = s.partition("::")
            if (src_part, cid_part) in dnr_src_ids or cid_part in dnr_bare_ids:
                return True
        if note_source:
            if (note_source, s) in dnr_src_ids or s in dnr_bare_ids:
                return True
            return False
        return s in dnr_bare_ids or any(cid == s for _src, cid in dnr_src_ids)

    def _descendant_belongs_to_dnr(note: VaultNote) -> bool:
        if not dnr_conv_slugs and not dnr_src_ids and not dnr_bare_ids:
            return False
        fm = note.frontmatter
        nsrc = note.source or ""
        for single_key in ("source_conversation", "source_conversation_id"):
            if _ref_matches_dnr(fm.get(single_key), nsrc):
                return True
        for list_key in ("source_conversations", "source_conversation_ids"):
            vals = fm.get(list_key)
            if isinstance(vals, list) and any(_ref_matches_dnr(v, nsrc) for v in vals):
                return True
        for rel_map in (note.relationships, note.inline_relationships):
            for tgt in rel_map.get("documents") or ():
                if tgt.lower() in dnr_conv_slugs:
                    return True
        if note.id.startswith("artifact::"):
            parts = note.id.split("::")
            if len(parts) >= 4:
                art_src, art_cid = parts[1], "::".join(parts[2:-1])
                if (art_src, art_cid) in dnr_src_ids or art_cid in dnr_bare_ids:
                    return True
        return False

    # Filter BEFORE Pass-1 slug_counts so excluded Ore/meta/stub slugs NEVER poison ambiguous_slugs!
    candidate_notes: list[VaultNote] = []
    for n in notes:
        if n.parse_error:
            stats.skipped += 1
            continue
        if is_dnr_flagged(n.frontmatter.get("do_not_remember")) or _descendant_belongs_to_dnr(n):
            stats.skipped += 1
            stats.skipped_dnr += 1
            continue
        if n.is_meta_note and not include_meta_notes:
            stats.skipped += 1
            stats.skipped_meta += 1
            continue
        if n.is_stub_or_error_note:
            stats.skipped += 1
            stats.skipped_stubs += 1
            continue
        if n.is_ore_note and not eff_include_raw:
            stats.skipped += 1
            stats.skipped_ore += 1
            continue
        if not eff_include_raw:
            if not (n.is_penfield_gold or (include_meta_notes and n.is_meta_note)):
                stats.skipped += 1
                stats.skipped_ineligible += 1
                continue
        else:
            if not (
                n.is_penfield_gold or n.is_recognized_ore or (include_meta_notes and n.is_meta_note)
            ):
                stats.skipped += 1
                stats.skipped_ineligible += 1
                continue
        if restrict_paths is not None:
            if n.rel_path not in restrict_paths:
                continue
        elif restrict_ids is not None and n.id not in restrict_ids:
            continue
        candidate_notes.append(n)

    if skip_if_empty and not candidate_notes:
        return stats

    # Pass 1: detect case-insensitive ambiguous duplicate slugs across eligible notes ONLY.
    slug_counts: dict[str, int] = {}
    for n in candidate_notes:
        skey = n.slug.lower()
        slug_counts[skey] = slug_counts.get(skey, 0) + 1
    ambiguous_slugs = {s for s, cnt in slug_counts.items() if cnt > 1}
    stats.ambiguous_slugs = len(ambiguous_slugs)

    ensure_private_dir(out_zip.parent)
    used_mem_ids: set[str] = set()
    used_uuid_lower: set[str] = set()
    used_art_paths: set[str] = set()
    slug_to_mem_id: dict[str, str] = {}
    eligible_notes: list[tuple[VaultNote, str]] = []
    mem_count = 0
    art_count = 0
    rel_count = 0

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{out_zip.name}.",
        suffix=".tmp",
        dir=str(out_zip.parent),
    )
    os.close(fd)
    tmp_zip = Path(tmp_name)

    try:
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            artifact_records: list[dict[str, Any]] = []
            pending_artifact_writes: list[tuple[str, bytes]] = []

            # Stream memories.jsonl directly into the ZIP entry to bound memory on large vaults.
            with zf.open(_zip_info("memories.jsonl"), "w") as mem_fh:
                for note in candidate_notes:
                    rel_sha = note.frontmatter.get("liberate_rel_sha256")
                    ov_raw = content_overrides.get(note.rel_path) if content_overrides else None
                    ov_dict = ov_raw if isinstance(ov_raw, dict) else None
                    if ov_dict is not None:
                        body = str(ov_dict.get("body") or "").replace("\x00", "").strip()
                    elif isinstance(ov_raw, str):
                        body = ov_raw.replace("\x00", "").strip()
                    else:
                        raw_clean = strip_relationships_section(
                            note.body,
                            expected_rel_sha=rel_sha if isinstance(rel_sha, str) else None,
                        )
                        if not eff_include_raw:
                            alt_sha = note.frontmatter.get("liberate_alt_branches_sha256")
                            raw_clean, _alt_mismatch, alt_unclosed = (
                                strip_alternate_branches_strict(
                                    raw_clean,
                                    expected_alt_sha=alt_sha if isinstance(alt_sha, str) else None,
                                )
                            )
                            if alt_unclosed:
                                print(
                                    f"Warning: skipping {note.rel_path} from bundle — missing or "
                                    "unclosed alternate-branches marker detected.",
                                    file=sys.stderr,
                                )
                                stats.skipped += 1
                                continue
                        body = raw_clean.replace("\x00", "").strip()
                    if not body:
                        stats.skipped += 1
                        continue

                    # Re-verify Gold/Ore eligibility on the effective overridden body/metadata
                    # so a current-run stub override (e.g. "- TBD") NEVER slips into Gold!
                    if ov_raw is not None:
                        eff_meta = (
                            dict(ov_dict["metadata"])
                            if (ov_dict and isinstance(ov_dict.get("metadata"), dict))
                            else dict(note.frontmatter)
                        )
                        eff_cls, _ = classify_gold_eligibility(
                            note_id=note.id,
                            note_type=eff_meta.get("note_type", note.frontmatter.get("note_type")),
                            memory_type=note.frontmatter.get("type")
                            or penfield_type_for(note.memory_type or note.note_type),
                            body=body,
                            metadata=eff_meta,
                            title=str(ov_dict.get("title") if ov_dict else note.title),
                        )
                        if eff_cls == "ineligible" or (eff_cls == "ore" and not eff_include_raw):
                            stats.skipped += 1
                            stats.skipped_stubs += 1
                            continue

                    base_id = (
                        (note.id or "").replace("\x00", "").strip()
                        or note.slug.replace("\x00", "").strip()
                        or "note"
                    )
                    if base_id.startswith("__"):
                        # Guard against penfield_import.py SKIP_SENTINEL_PREFIX ("__")
                        base_id = f"id-{base_id}"
                    mem_id = base_id
                    suffix_num = 2
                    while mem_id in used_mem_ids or (
                        _UUID_RE.match(mem_id) and mem_id.lower() in used_uuid_lower
                    ):
                        mem_id = f"{base_id}-{suffix_num}"
                        suffix_num += 1
                    used_mem_ids.add(mem_id)
                    if _UUID_RE.match(mem_id):
                        used_uuid_lower.add(mem_id.lower())

                    mem_content = body
                    if len(body) > MAX_MEMORY_CHARS:
                        art_path = _safe_artifact_path(note.rel_path, used_art_paths)
                        raw_bytes, was_truncated = _cap_artifact_bytes(body)
                        if was_truncated:
                            stats.truncated_artifacts += 1
                        digest = hashlib.sha256(raw_bytes).hexdigest()
                        # Omit content_type so penfield-import v2.0.1 never false-positives
                        # on server MIME header normalization (e.g. text/markdown; charset=utf-8).
                        artifact_records.append(
                            {
                                "path": art_path,
                                "size_bytes": len(raw_bytes),
                                "sha256": digest,
                            }
                        )
                        pending_artifact_writes.append(("artifacts" + art_path, raw_bytes))
                        art_count += 1
                        # Link full artifact strictly in content (NEVER metadata.artifact_path,
                        # which Penfield's API strips server-side and breaks readback checks).
                        mem_content = _smart_truncate(body, TRUNCATE_TARGET, art_path)

                    mem_type = penfield_type_for(note.memory_type or note.note_type)
                    importance = _clamp01(note.frontmatter.get("importance"), 0.5)
                    confidence = _clamp01(note.frontmatter.get("confidence"), None)
                    meta_dict = _json_safe_metadata(
                        note,
                        override_meta=(
                            ov_dict["metadata"]
                            if (ov_dict and isinstance(ov_dict.get("metadata"), dict))
                            else None
                        ),
                    )
                    meta_dict.pop("artifact_path", None)
                    raw_tags = (
                        list(ov_dict["tags"])
                        if (ov_dict and isinstance(ov_dict.get("tags"), list))
                        else note.tags
                    )
                    tags = normalize_tags(raw_tags)

                    rec: dict[str, Any] = {
                        "id": mem_id,
                        "content": mem_content,
                        "memory_type": mem_type,
                        "source_type": "api_import",
                        "importance": importance,
                        "tags": tags,
                        "metadata": meta_dict,
                    }
                    if confidence is not None:
                        rec["confidence"] = confidence

                    line_bytes = (
                        json.dumps(rec, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n"
                    ).encode("utf-8")
                    if len(line_bytes) > _MAX_ZIP_RECORD_BYTES:
                        raise ValueError(
                            f"memories.jsonl record for {note.rel_path} exceeds "
                            f"{_MAX_ZIP_RECORD_BYTES} bytes"
                        )
                    mem_fh.write(line_bytes)
                    mem_count += 1

                    if note.slug.lower() not in ambiguous_slugs:
                        slug_to_mem_id[note.slug.lower()] = mem_id
                    eligible_notes.append((note, mem_id))

            # Write oversized artifact blobs in deterministic sorted order.
            for entry_name, raw_bytes in sorted(pending_artifact_writes, key=lambda x: x[0]):
                zf.writestr(_zip_info(entry_name), raw_bytes)
            pending_artifact_writes.clear()

            # Stream artifacts.jsonl in deterministic sorted order.
            with zf.open(_zip_info("artifacts.jsonl"), "w") as art_fh:
                for arec in sorted(artifact_records, key=lambda r: r["path"]):
                    art_bytes = (
                        json.dumps(arec, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n"
                    ).encode("utf-8")
                    if len(art_bytes) > _MAX_ZIP_RECORD_BYTES:
                        raise ValueError(
                            f"artifacts.jsonl record for {arec['path']} exceeds "
                            f"{_MAX_ZIP_RECORD_BYTES} bytes"
                        )
                    art_fh.write(art_bytes)

            # Stream relationships.jsonl
            seen_edges: set[tuple[str, str, str]] = set()
            used_rel_ids: set[str] = set()
            with zf.open(_zip_info("relationships.jsonl"), "w") as rel_fh:
                for note, from_id in eligible_notes:
                    merged_rels: dict[str, list[str]] = {}
                    ov_r = content_overrides.get(note.rel_path) if content_overrides else None
                    if isinstance(ov_r, dict) and isinstance(ov_r.get("relationships"), dict):
                        for rtype, targets in ov_r["relationships"].items():
                            if rtype in VALID_REL_TYPES and isinstance(targets, list):
                                merged_rels.setdefault(rtype, []).extend(
                                    str(t) for t in targets if isinstance(t, str)
                                )
                    else:
                        for src_map in (note.relationships, note.inline_relationships):
                            for rtype, targets in src_map.items():
                                if rtype in VALID_REL_TYPES:
                                    merged_rels.setdefault(rtype, []).extend(targets)

                    for rtype in sorted(merged_rels):
                        for target_slug in sorted(set(merged_rels[rtype])):
                            to_id = slug_to_mem_id.get(target_slug.lower())
                            if not to_id:
                                continue
                            if from_id == to_id or (
                                _UUID_RE.match(from_id) and from_id.lower() == to_id.lower()
                            ):
                                continue
                            edge_key = (from_id, to_id, rtype)
                            if edge_key in seen_edges:
                                continue
                            seen_edges.add(edge_key)
                            rel_id = (
                                "rel-"
                                + hashlib.sha256(f"{from_id}|{to_id}|{rtype}".encode()).hexdigest()[
                                    :16
                                ]
                            )
                            k = 2
                            while rel_id in used_rel_ids:
                                rel_id = f"{rel_id}-{k}"
                                k += 1
                            used_rel_ids.add(rel_id)
                            rrec = {
                                "id": rel_id,
                                "from_id": from_id,
                                "to_id": to_id,
                                "relationship_type": rtype,
                                "direction_type": "DIRECTED",
                                "strength": 0.8,
                                "confidence": 0.8,
                            }
                            rel_bytes = (
                                json.dumps(
                                    rrec, ensure_ascii=False, allow_nan=False, sort_keys=True
                                )
                                + "\n"
                            ).encode("utf-8")
                            if len(rel_bytes) > _MAX_ZIP_RECORD_BYTES:
                                raise ValueError(
                                    f"relationships.jsonl record for {note.rel_path} exceeds "
                                    f"{_MAX_ZIP_RECORD_BYTES} bytes"
                                )
                            rel_fh.write(rel_bytes)
                            rel_count += 1

            zf.writestr(_zip_info("contexts.jsonl"), b"")
            zf.writestr(_zip_info("documents.jsonl"), b"")

            manifest = {
                "schema_version": "1.0.0",
                "source_tenant_id": source_tenant_id,
                "generator": "penfield-liberate",
                "generator_version": __version__,
                "gold_only": not eff_include_raw,
                "excluded_ore_count": stats.skipped_ore,
                "excluded_dnr_count": stats.skipped_dnr,
                "counts": {
                    "memories": mem_count,
                    "relationships": rel_count,
                    "contexts": 0,
                    "artifacts": art_count,
                    "documents": 0,
                },
            }
            zf.writestr(
                _zip_info("manifest.json"),
                json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False, sort_keys=True)
                + "\n",
            )

        if skip_if_empty and mem_count == 0:
            tmp_zip.unlink(missing_ok=True)
            stats.memories = 0
            stats.relationships = 0
            stats.artifacts = 0
            return stats

        os.chmod(tmp_zip, 0o600)
        os.replace(tmp_zip, out_zip)
    except Exception:
        tmp_zip.unlink(missing_ok=True)
        raise

    stats.memories = mem_count
    stats.relationships = rel_count
    stats.artifacts = art_count
    return stats
