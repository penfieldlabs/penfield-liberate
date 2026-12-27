"""Tests for 24-type wikilink portability, Skill instructions, Ollama num_ctx, and drift."""

from __future__ import annotations

import json
from pathlib import Path

from liberate.cli import main
from liberate.extractors import llm as llm_mod
from liberate.extractors.consolidate import consolidate
from liberate.extractors.extract import Entity, ExtractedItem, ExtractionResult, Relationship
from liberate.fingerprint import fingerprint_path, leak_scan
from liberate.schema import VALID_REL_TYPES
from liberate.vault_io import render_note
from liberate.verify import verify_vault


def test_all_24_wikilink_types_pass_verify_and_preserve_anchors(tmp_path):
    vault = tmp_path / "vault"
    vault.mkdir()
    target_path = vault / "target-note.md"
    target_path.write_text(
        render_note(
            {
                "id": "target-note",
                "type": "fact",
                "note_type": "fact",
                "title": "Target Note",
                "tags": ["imported"],
            },
            "# Target Note\n\n## Section One\n\nDurable content.\n",
        ),
        encoding="utf-8",
    )

    rels = {rtype: ["target-note"] for rtype in sorted(VALID_REL_TYPES)}
    assert len(rels) == 24
    hub_path = vault / "hub-note.md"
    hub_path.write_text(
        render_note(
            {
                "id": "hub-note",
                "type": "insight",
                "note_type": "insight",
                "title": "Hub Note",
                "tags": ["imported"],
            },
            "# Hub Note\n\nLinks with all 24 standard types.\n",
            relationships=rels,
            title_map={"target-note": "Target Note"},
            self_slug="hub-note",
        ),
        encoding="utf-8",
    )

    # Anchor link note (verify --fix must preserve #section-one)
    anchor_path = vault / "anchor-note.md"
    anchor_path.write_text(
        "---\nid: anchor-note\ntype: fact\nnote_type: fact\ntitle: Anchor Note\n"
        'tags: [imported]\nsupports:\n  - "[[TARGET-NOTE#Section One]]"\n---\n\n'
        "# Anchor Note\n\nBody.\n",
        encoding="utf-8",
    )

    rep = verify_vault(vault, fix=True, rebuild_reports=True)
    assert rep.ok, [i.to_dict() for i in rep.errors]
    fixed_anchor = anchor_path.read_text(encoding="utf-8")
    assert "[[target-note#Section One]]" in fixed_anchor


def test_skill_instructions_disclose_processing_and_never_request_bundle_or_push(tmp_path):
    syn_claude = Path(__file__).parent / "fixtures" / "synthetic" / "claude"
    out = tmp_path / "skill_out"
    assert main(["export", str(syn_claude), "-o", str(out), "--skill"]) == 0
    skill_md = (out / "SKILL.md").read_text(encoding="utf-8")
    agents_md = (out / "AGENTS.md").read_text(encoding="utf-8")

    assert "Data-Processing Disclosure" in skill_md
    assert "Data-processing notice" in agents_md
    assert "penfield-liberate verify ./vault --fix --consolidate" in skill_md
    assert "penfield-liberate bundle ./vault" not in skill_md
    assert "penfield-liberate bundle ./vault" not in agents_md


def test_ollama_passes_detected_num_ctx_and_consolidate_tracks_entity_source(monkeypatch):
    captured: list[dict] = []

    class _Resp:
        status_code = 200

        def __init__(self, payload: dict):
            self._payload = payload

        def json(self) -> dict:
            return self._payload

        def raise_for_status(self) -> None:
            return None

    import httpx

    def _fake_post(url: str, json: dict | None = None, timeout: float = 0):
        if url.endswith("/api/show"):
            return _Resp({"model_info": {"llama.context_length": 16384}})
        captured.append(dict(json or {}))
        return _Resp({"message": {"content": "{}"}})

    monkeypatch.setattr(httpx, "post", _fake_post)
    llm_mod._OLLAMA_CTX_CACHE.clear()
    prov = llm_mod.OllamaProvider(model="llama3.1-test")
    prov.extract("sys", "user")
    assert captured and captured[0].get("options", {}).get("num_ctx") == 16384

    # Opposing edges block near-duplicate merging + entity source tracking
    a = ExtractedItem(
        id="a1",
        type="fact",
        note_type="fact",
        content="We use PostgreSQL 16 for primary billing storage in production.",
        source="claude",
        source_conversation_id="c1",
    )
    b = ExtractedItem(
        id="b1",
        type="fact",
        note_type="fact",
        content="We use PostgreSQL 16 for primary billing storage in production now.",
        source="claude",
        source_conversation_id="c2",
    )
    cons = consolidate(
        [
            ExtractionResult(
                conversation_id="c1",
                items=[a],
                entities=[Entity(name="PostgreSQL", type="tool", facts=["Primary DB"])],
            ),
            ExtractionResult(conversation_id="c2", items=[b]),
        ],
        extra_relationships=[Relationship("b1", "a1", "supersedes", 0.9)],
    )
    assert len(cons.items) == 2
    assert cons.entities[0].source == "claude"


def test_fingerprint_collapses_dynamic_maps_and_preserves_real_model_slugs(tmp_path):
    src = tmp_path / "exp"
    src.mkdir()
    (src / "memories.json").write_text(
        json.dumps(
            {
                "conversations_memory": {"user-specific-key": "text"},
                "project_memories": {"proj-uuid-secret": "text"},
            }
        ),
        encoding="utf-8",
    )
    (src / "conversations.json").write_text(
        json.dumps(
            [
                {
                    "id": "c1",
                    "default_model_slug": "gpt-4o-2024-08-06",
                    "mapping": {},
                }
            ]
        ),
        encoding="utf-8",
    )
    fp = fingerprint_path(src)
    assert leak_scan(fp) == []
    assert "gpt-4o-2024-08-06" in fp["enums"].get("default_model_slug", [])
    assert not any("user-specific-key" in p for p in fp["paths"])


def test_contradictory_decisions_and_ambiguous_first_name_persons_stay_separate():
    d1 = ExtractedItem(
        id="d1",
        type="decision",
        note_type="decision",
        content="We decided to migrate from Redis to Postgres for durable transaction logging.",
        source="claude",
        source_conversation_id="c1",
    )
    d2 = ExtractedItem(
        id="d2",
        type="decision",
        note_type="decision",
        content="We decided to migrate from Postgres to Redis for durable transaction logging.",
        source="claude",
        source_conversation_id="c2",
    )
    cons = consolidate(
        [
            ExtractionResult(
                conversation_id="c1",
                items=[d1],
                entities=[Entity(name="Alex", type="person", facts=["Lives in Seattle"])],
            ),
            ExtractionResult(
                conversation_id="c2",
                items=[d2],
                entities=[Entity(name="Alex", type="person", facts=["Lives in Austin"])],
            ),
        ]
    )
    assert len(cons.items) == 2
    alex_profiles = [e for e in cons.entities if e.name == "Alex"]
    assert len(alex_profiles) == 2
    assert any(mc.get("reason") == "ambiguous_person_name" for mc in cons.merge_candidates)


def test_conversation_titled_index_avoids_duplicate_slug_and_estimate_prints_usd(tmp_path, capsys):
    src = tmp_path / "idx_src"
    src.mkdir()
    (src / "conversations.json").write_text(
        json.dumps(
            [
                {
                    "uuid": "c-idx",
                    "name": "Index",
                    "chat_messages": [
                        {
                            "sender": "human",
                            "text": "We decided to keep our index layout simple and fast.",
                        },
                        {"sender": "assistant", "text": "Agreed."},
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    out = tmp_path / "idx_out"
    assert main(["export", str(src), "-o", str(out)]) == 0
    assert main(["verify", str(out / "vault")]) == 0

    assert main(["extract", str(src), "--estimate-only", "--llm-provider", "openrouter"]) == 0
    err = capsys.readouterr().err
    assert "est. cost:" in err
    assert "$" in err
