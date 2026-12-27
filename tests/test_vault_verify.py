"""Tests for canonical Vault-as-IR, dual-write parity, multi-source merge, reports, and verify."""

from __future__ import annotations

import json
from pathlib import Path

from liberate.cli import main
from liberate.extractors.triage import triage
from liberate.output.vault import write_vault
from liberate.parsers.registry import detect_and_parse
from liberate.schema import PENFIELD_WRITABLE_TYPES
from liberate.vault_io import read_vault
from liberate.verify import verify_vault

SYN = Path(__file__).parent / "fixtures" / "synthetic"


def test_vault_dual_write_structural_links_and_reports(tmp_path):
    convs = detect_and_parse(SYN / "claude")
    results = triage(convs, min_signal=-1.0, min_messages=1)
    kept = [(r.conversation, max(r.score, 0.5)) for r in results if r.keep]
    vault_dir = tmp_path / "vault"
    stats = write_vault(
        kept,
        convs,
        results,
        vault_dir,
        meta_dir=tmp_path / "meta",
        init_obsidian=True,
    )
    assert stats.files_written >= 5
    assert stats.artifacts_written >= 1
    assert stats.relationships_written >= 2
    assert (vault_dir / "INDEX.md").exists()
    assert (vault_dir / "GRAPH_REPORT.md").exists()
    assert (vault_dir / ".obsidian" / "plugins" / "wikilink-types" / "data.json").exists()
    assert not (vault_dir / ".obsidian" / "plugins" / "obsidian-wikilink-types").exists()

    notes = read_vault(vault_dir)
    by_note_type = {}
    for n in notes:
        assert n.memory_type in PENFIELD_WRITABLE_TYPES
        assert len(n.tags) <= 10
        assert n.relationships == n.inline_relationships
        by_note_type.setdefault(n.note_type, []).append(n)

    # Deterministic structural links in zero-LLM mode:
    # 1. project_doc part_of project
    pdocs = by_note_type.get("project_doc", [])
    assert pdocs and "part_of" in pdocs[0].relationships
    # 2. design_chat part_of project
    dchats = by_note_type.get("design_chat", [])
    assert dchats and "part_of" in dchats[0].relationships
    # 3. standalone artifact documents conversation
    arts = by_note_type.get("artifact", [])
    assert arts and "documents" in arts[0].relationships

    # Deterministic verifier must report 0 errors
    rep = verify_vault(vault_dir)
    assert rep.ok, [i.to_dict() for i in rep.errors]


def test_multi_source_merge_preserves_both_sources(tmp_path):
    vault_dir = tmp_path / "vault"
    meta_dir = tmp_path / "meta"

    # First run: Claude
    claude_convs = detect_and_parse(SYN / "claude")
    c_res = triage(claude_convs, min_signal=-1.0, min_messages=1)
    c_kept = [(r.conversation, max(r.score, 0.5)) for r in c_res if r.keep]
    write_vault(c_kept, claude_convs, c_res, vault_dir, meta_dir=meta_dir)
    after_claude = {n.slug for n in read_vault(vault_dir) if not n.is_meta_note}

    # Second run: ChatGPT into the SAME vault dir
    cg_convs = detect_and_parse(SYN / "chatgpt")
    g_res = triage(cg_convs, min_signal=-1.0, min_messages=1)
    g_kept = [(r.conversation, max(r.score, 0.5)) for r in g_res if r.keep]
    write_vault(g_kept, cg_convs, g_res, vault_dir, meta_dir=meta_dir)
    after_both = read_vault(vault_dir)
    slugs_both = {n.slug for n in after_both if not n.is_meta_note}

    # Every Claude note survived and ChatGPT notes were added
    assert after_claude.issubset(slugs_both)
    sources = {n.source for n in after_both if n.source}
    assert {"claude", "chatgpt"}.issubset(sources)

    # Re-running Claude a second time is idempotent (no duplicate -2 notes created)
    write_vault(c_kept, claude_convs, c_res, vault_dir, meta_dir=meta_dir)
    after_rerun = {n.slug for n in read_vault(vault_dir) if not n.is_meta_note}
    assert after_rerun == slugs_both

    assert verify_vault(vault_dir).ok


def test_verify_detects_and_fixes_parity_type_tags_and_self_loops(tmp_path):
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "target-note.md").write_text(
        "---\nid: t1\ntype: fact\nnote_type: fact\ntitle: Target Note\ntags:\n  - valid\n---\n\n"
        "# Target Note\n\nBody.\n",
        encoding="utf-8",
    )
    # Broken note: invalid type 'decision', >10 unnormalized tags, frontmatter-only edge,
    # body-only edge, and a self-relationship
    bad_note = vault / "broken-note.md"
    bad_note.write_text(
        "---\n"
        "id: b1\n"
        "type: decision\n"
        "note_type: decision\n"
        "title: Broken Note\n"
        "tags: [Tag One, Tag_Two, a, b, c, d, e, f, g, h, i, j]\n"
        "supports:\n"
        '  - "[[target-note]]"\n'
        '  - "[[broken-note]]"\n'
        "---\n\n"
        "# Broken Note\n\n"
        "Some prose linking [[target-note|Target Note @references]].\n",
        encoding="utf-8",
    )

    rep_before = verify_vault(vault)
    assert not rep_before.ok
    codes = {i.code for i in rep_before.errors}
    assert "INVALID_TYPE" in codes
    assert "TOO_MANY_TAGS" in codes
    assert "PARITY_MISSING_INLINE" in codes
    assert "PARITY_MISSING_FRONTMATTER" in codes
    assert "SELF_RELATIONSHIP" in codes

    rep_after = verify_vault(vault, fix=True, rebuild_reports=True)
    assert rep_after.files_repaired >= 1
    assert rep_after.ok, [i.to_dict() for i in rep_after.errors]

    repaired = {n.slug: n for n in read_vault(vault)}["broken-note"]
    assert repaired.memory_type == "conversation"
    assert repaired.note_type == "decision"
    assert len(repaired.tags) <= 10
    assert repaired.relationships == {"references": ["target-note"], "supports": ["target-note"]}
    assert repaired.inline_relationships == repaired.relationships
    assert (vault / "INDEX.md").exists()
    assert (vault / "GRAPH_REPORT.md").exists()


def _cg_msg(
    nid: str,
    parent: str | None,
    role: str,
    text: str,
    *,
    ct: str = "text",
    ts: float = 1700000000.0,
    recipient: str | None = None,
    extra_content: dict | None = None,
    extra_meta: dict | None = None,
) -> dict:
    content: dict = {"content_type": ct, "parts": [text]} if ct == "text" else {"content_type": ct}
    if extra_content:
        content.update(extra_content)
    msg: dict = {
        "id": nid,
        "author": {"role": role, "name": None},
        "create_time": ts,
        "content": content,
        "metadata": dict(extra_meta or {}),
    }
    if recipient is not None:
        msg["recipient"] = recipient
    return {"id": nid, "parent": parent, "children": [], "message": msg}


def _cg_conv(
    cid: str,
    title: str,
    nodes: list[dict],
    *,
    current_node: str | None = None,
    extra: dict | None = None,
) -> dict:
    mapping: dict[str, dict] = {
        "root": {"id": "root", "parent": None, "children": [], "message": None}
    }
    for n in nodes:
        mapping[n["id"]] = n
        p = n.get("parent")
        if p in mapping:
            mapping[p]["children"].append(n["id"])
    conv: dict = {
        "id": cid,
        "title": title,
        "create_time": 1700000000.0,
        "update_time": 1700000100.0,
        "current_node": current_node
        if current_node is not None
        else (nodes[-1]["id"] if nodes else None),
        "mapping": mapping,
    }
    if extra:
        conv.update(extra)
    return conv


def test_verify_and_fix_do_not_fail_or_corrupt_on_wikilink_prose(tmp_path):
    src = tmp_path / "cg_wiki"
    src.mkdir()
    msg_text = (
        "Let's discuss Obsidian syntax like [[note-a|Note A @supports]] in prose.\n"
        "And inline code `[[note-b|Note B @contradicts]]`.\n"
        "```markdown\n[[note-c|Note C @supersedes]]\n```"
    )
    conv = _cg_conv(
        "c-wiki", "Obsidian Syntax Discussion", [_cg_msg("u1", "root", "user", msg_text)]
    )
    (src / "conversations-000.json").write_text(json.dumps([conv]), encoding="utf-8")

    out = tmp_path / "out_wiki"
    assert main(["export", str(src), "-o", str(out)]) == 0
    vault = out / "vault"

    rep1 = verify_vault(vault, fix=False)
    assert rep1.ok, [i.to_dict() for i in rep1.issues]

    rep2 = verify_vault(vault, fix=True)
    assert rep2.ok, [i.to_dict() for i in rep2.issues]
    note_txt = next((vault / "conversations" / "chatgpt").glob("*.md")).read_text(encoding="utf-8")
    assert "supports:" not in note_txt
    assert "contradicts:" not in note_txt
    assert "supersedes:" not in note_txt
