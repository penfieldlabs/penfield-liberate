"""Generate INDEX.md and GRAPH_REPORT.md directly from the canonical vault on disk."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from ..schema import sanitize_wikilink_alias
from ..vault_io import VaultNote, read_vault, render_note, write_text_if_changed


def _safe_int(val: Any, default: int = 0) -> int:
    if isinstance(val, bool) or val is None:
        return default
    if isinstance(val, float) and not math.isfinite(val):
        return default
    try:
        return int(val)
    except (TypeError, ValueError, OverflowError):
        return default


def _safe_float(val: Any, default: float = 0.0) -> float:
    if isinstance(val, bool) or val is None:
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError, OverflowError):
        return default


def _link(note: VaultNote, *, in_table: bool = False) -> str:
    title = sanitize_wikilink_alias(note.title, fallback=note.slug)
    slug_txt = note.slug.replace("|", r"\|") if in_table else note.slug
    if title and title != note.slug:
        sep = r"\|" if in_table else "|"
        return f"[[{slug_txt}{sep}{title}]]"
    return f"[[{slug_txt}]]"


def generate_index(
    notes: list[VaultNote],
    *,
    partial_info: dict[str, Any] | None = None,
) -> str:
    """Render ``INDEX.md`` summarizing the vault's notes, projects, and top hubs."""
    content_notes = [n for n in notes if not n.is_meta_note and not n.parse_error]
    by_note_type: Counter[str] = Counter(n.note_type or "reference" for n in content_notes)
    by_source: Counter[str] = Counter(n.source or "unknown" for n in content_notes)
    edge_count = sum(len(ts) for n in content_notes for ts in n.relationships.values())

    lines: list[str] = [
        "# Liberated Knowledge Vault",
        "",
        "Open, local-first Markdown + typed wikilink knowledge base. "
        "See [[GRAPH_REPORT|Graph Report]] for structure, hubs, and pipeline health.",
        "",
    ]
    if partial_info:
        damaged = [str(f) for f in (partial_info.get("damaged_files") or []) if f]
        saved_cnt = partial_info.get("saved_conversations")
        err_cnt = partial_info.get("extraction_errors", 0)
        lines += [
            "> [!WARNING] Partial export (`completed_partial`)",
            "> Some source data could not be processed and was skipped with `--allow-partial`.",
        ]
        if damaged:
            lines.append(f"> - **Damaged file(s):** {', '.join(f'`{f}`' for f in damaged)}")
        if saved_cnt is not None:
            lines.append(f"> - **Saved conversations:** {saved_cnt}")
        if err_cnt:
            lines.append(f"> - **Extraction errors:** {err_cnt}")
        lines.append("")
    lines += [
        "## Overview",
        "",
        f"- **Total notes:** {len(content_notes)}",
        f"- **Typed relationships:** {edge_count}",
        f"- **Sources:** {', '.join(f'{k} ({v})' for k, v in sorted(by_source.items())) or 'none'}",
        "",
        "## By Note Type",
        "",
        "| Note Type | Count |",
        "| --- | --- |",
    ]
    for nt, count in sorted(by_note_type.items()):
        lines.append(f"| `{nt}` | {count} |")
    lines.append("")

    # Native context: native memories, custom instructions, projects
    jewels = [
        n
        for n in content_notes
        if n.note_type in ("native_memory", "custom_instructions", "project")
    ]
    if jewels:
        lines += ["## Core Context (Memories, Instructions & Projects)", ""]
        for n in sorted(jewels, key=lambda x: (x.note_type, x.title.lower()))[:50]:
            lines.append(f"- `{n.note_type}` — {_link(n)}")
        lines.append("")

    # Distilled memories & entities if present
    entities = [n for n in content_notes if n.note_type == "entity"]
    if entities:
        lines += ["## Key Entities", ""]
        for n in sorted(
            entities,
            key=lambda x: (-_safe_int(x.frontmatter.get("conversations"), 0), x.title.lower()),
        )[:30]:
            conv_cnt = _safe_int(n.frontmatter.get("conversations"), 0)
            suffix = f" ({conv_cnt} conversations)" if conv_cnt else ""
            lines.append(f"- {_link(n)}{suffix}")
        lines.append("")

    # Top conversations by importance
    convs = [
        n for n in content_notes if n.note_type in ("conversation", "design_chat", "group_chat")
    ]
    if convs:
        lines += ["## Highest-Signal Conversations", ""]
        ranked = sorted(
            convs,
            key=lambda x: (
                -_safe_float(x.frontmatter.get("importance"), 0.0),
                -_safe_int(x.frontmatter.get("messages"), 0),
                x.title.lower(),
            ),
        )[:25]
        for n in ranked:
            imp = n.frontmatter.get("importance")
            date = str(n.frontmatter.get("created") or "")[:10]
            meta = ", ".join(p for p in (n.source, date, f"signal {imp}" if imp else "") if p)
            lines.append(f"- {_link(n)}" + (f" _({meta})_" if meta else ""))
        lines.append("")

    return render_note(
        {
            "id": "vault-index",
            "type": "reference",
            "note_type": "index",
            "title": "Liberated Knowledge Vault",
            "tags": ["liberate", "index"],
        },
        "\n".join(lines),
        relationships={},
    )


def generate_graph_report(
    notes: list[VaultNote],
    *,
    pipeline_health: dict[str, Any] | None = None,
) -> str:
    """Render ``GRAPH_REPORT.md`` with graph metrics, top hubs, edge breakdown, and health."""
    content_notes = [n for n in notes if not n.is_meta_note and not n.parse_error]
    slug_counts: Counter[str] = Counter(n.slug.lower() for n in content_notes)
    ambiguous_lower = {s for s, c in slug_counts.items() if c > 1}
    by_slug_lower = {
        n.slug.lower(): n for n in content_notes if n.slug.lower() not in ambiguous_lower
    }
    in_degree: Counter[str] = Counter()
    out_degree: Counter[str] = Counter()
    resolved_out_degree: Counter[str] = Counter()
    rel_counts: Counter[str] = Counter()
    broken_count = 0

    for n in content_notes:
        for rel, targets in n.relationships.items():
            for tgt in targets:
                out_degree[n.rel_path] += 1
                rel_counts[rel] += 1
                tgt_note = by_slug_lower.get(tgt.lower())
                if tgt_note is not None:
                    in_degree[tgt_note.rel_path] += 1
                    resolved_out_degree[n.rel_path] += 1
                else:
                    broken_count += 1

    total_edges = sum(rel_counts.values())
    orphans = [
        n
        for n in content_notes
        if in_degree[n.rel_path] == 0 and resolved_out_degree[n.rel_path] == 0
    ]
    by_penfield_type = Counter(n.memory_type or "reference" for n in content_notes)

    lines: list[str] = [
        "# Graph Report",
        "",
        "## Summary",
        "",
        f"- **Notes:** {len(content_notes)}",
        f"- **Typed relationships:** {total_edges}",
        f"- **Connected notes:** {len(content_notes) - len(orphans)}",
        f"- **Unlinked notes:** {len(orphans)}",
        f"- **Unresolved link targets:** {broken_count}",
        "",
        "## Penfield Memory Types",
        "",
        "| Penfield Type | Count |",
        "| --- | --- |",
    ]
    for mtype, count in sorted(by_penfield_type.items()):
        lines.append(f"| `{mtype}` | {count} |")
    lines.append("")

    lines += ["## Relationship Types", ""]
    if rel_counts:
        lines += ["| Relationship | Count |", "| --- | --- |"]
        for rel, count in rel_counts.most_common():
            lines.append(f"| `@{rel}` | {count} |")
    else:
        lines.append("_No typed relationships yet. Run `extract` or `--skill` to build the graph._")
    lines.append("")

    lines += ["## Top Hubs (Highest Degree)", ""]
    hubs = sorted(
        (
            (
                in_degree[n.rel_path] + out_degree[n.rel_path],
                in_degree[n.rel_path],
                out_degree[n.rel_path],
                n,
            )
            for n in content_notes
            if in_degree[n.rel_path] + out_degree[n.rel_path] > 0
        ),
        key=lambda item: (-item[0], -item[1], item[3].rel_path),
    )[:20]
    if hubs:
        lines += [
            "| Note | Note Type | In | Out | Total |",
            "| --- | --- | --- | --- | --- |",
        ]
        for deg, ind, outd, n in hubs:
            lines.append(
                f"| {_link(n, in_table=True)} | `{n.note_type}` | {ind} | {outd} | {deg} |"
            )
    else:
        lines.append("_None yet._")
    lines.append("")

    if pipeline_health:
        lines += ["## Pipeline Health", ""]
        for key, val in sorted(pipeline_health.items()):
            lines.append(f"- **{key}:** {val}")
        lines.append("")

    return render_note(
        {
            "id": "vault-graph-report",
            "type": "reference",
            "note_type": "report",
            "title": "Graph Report",
            "tags": ["liberate", "report"],
        },
        "\n".join(lines),
        relationships={},
    )


def _load_sibling_pipeline_health(vault_dir: Path) -> dict[str, Any] | None:
    """Load summary pipeline health from sibling ``../meta/stats.json`` when available."""
    root = Path(vault_dir).resolve()
    candidates = [root.parent / "meta" / "stats.json", root / "meta" / "stats.json"]
    for stats_path in candidates:
        if not stats_path.is_file() or stats_path.is_symlink():
            continue
        try:
            data = json.loads(stats_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        health: dict[str, Any] = {}
        mapping = (
            ("total_items", "total_source_items"),
            ("files_written", "notes_written_this_run"),
            ("preserved_edited", "preserved_user_edited_notes"),
            ("skipped", "skipped_by_triage"),
            ("artifacts_written", "artifacts_extracted"),
            ("media_refs", "media_references"),
        )
        for src_k, dst_k in mapping:
            if src_k in data:
                health[dst_k] = data[src_k]
        if health:
            return health
    return None


def _load_sibling_partial_info(vault_dir: Path) -> dict[str, Any] | None:
    """Load partial-completion metadata from sibling ``../meta/job.json`` when present."""
    root = Path(vault_dir).resolve()
    for job_path in (root.parent / "meta" / "job.json", root / "meta" / "job.json"):
        if not job_path.is_file() or job_path.is_symlink():
            continue
        try:
            data = json.loads(job_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and data.get("status") == "completed_partial":
            return {
                "damaged_files": list(data.get("damaged_files") or []),
                "saved_conversations": data.get("saved_conversations"),
                "failed_shards": data.get("failed_shards", 0),
                "extraction_errors": data.get("extraction_errors", 0),
            }
    return None


def write_vault_reports(
    vault_dir: Path,
    *,
    pipeline_health: dict[str, Any] | None = None,
    preserve_existing: bool = False,
    partial_info: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Generate and write ``INDEX.md`` and ``GRAPH_REPORT.md`` from *vault_dir*."""
    root = Path(vault_dir)
    notes = read_vault(root)
    if pipeline_health is None:
        pipeline_health = _load_sibling_pipeline_health(root)
    if partial_info is None:
        partial_info = _load_sibling_partial_info(root)
    index_path = root / "INDEX.md"
    report_path = root / "GRAPH_REPORT.md"
    if not (preserve_existing and index_path.exists()):
        write_text_if_changed(index_path, generate_index(notes, partial_info=partial_info))
    if not (preserve_existing and report_path.exists()):
        write_text_if_changed(
            report_path, generate_graph_report(notes, pipeline_health=pipeline_health)
        )
    return index_path, report_path
