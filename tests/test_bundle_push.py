"""Tests for Penfield ZIP bundle generation and vault/bundle push.

Validates generated ``penfield-bundle.zip`` BOTH against our contract assertions AND
directly against the installed ``penfield_import`` ``validate_zip_manifest`` +
``parse_vault`` validators.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from liberate.extractors.consolidate import EntityProfile
from liberate.extractors.extract import ExtractedItem, Relationship
from liberate.extractors.triage import triage
from liberate.ingest import bridge
from liberate.output.bundle import build_bundle
from liberate.output.vault import write_extracted, write_vault
from liberate.parsers.base import NormalizedConversation, NormalizedMessage
from liberate.parsers.registry import detect_and_parse
from liberate.schema import (
    MAX_MEMORY_CHARS,
    ORE_NOTE_TYPES,
    PENFIELD_WRITABLE_TYPES,
    VALID_REL_TYPES,
)

penfield_import = pytest.importorskip("penfield_import")

SYN = Path(__file__).parent / "fixtures" / "synthetic"


def test_bundle_strict_contract_and_oversized_artifact(tmp_path):
    # Include Claude + ChatGPT synthetic exports, distilled Gold notes + relationships,
    # PLUS a synthetic oversized (>10k char) Tier-0 Gold note (native_memory)
    vault_dir = tmp_path / "vault"
    meta_dir = tmp_path / "meta"

    for src in ("claude", "chatgpt"):
        convs = detect_and_parse(SYN / src)
        res = triage(convs, min_signal=-1.0, min_messages=1)
        kept = [(r.conversation, max(r.score, 0.5)) for r in res if r.keep]
        write_vault(kept, convs, res, vault_dir, meta_dir=meta_dir)

    big_gold = NormalizedConversation(
        id="big-gold-mem-1",
        source="claude",
        title="Very Long Consolidated Native Memory",
        created_at="2026-04-01T10:00:00Z",
        updated_at="2026-04-01T11:00:00Z",
        messages=[
            NormalizedMessage("assistant", "Durable architecture paragraph.\n\n" * 800),
        ],
        message_count=1,
        assistant_word_count=2400,
        kind="native_memory",
    )
    res_big = triage([big_gold], min_signal=-1.0, min_messages=1)
    write_vault([(big_gold, 0.9)], [big_gold], res_big, vault_dir, meta_dir=meta_dir)

    # Add distilled Gold items + non-stub entity + Gold->Gold relationships
    i1 = ExtractedItem("conversation", "Chose Postgres over MongoDB for billing ACID guarantees.")
    i2 = ExtractedItem("fact", "Engineering team has deep Postgres operations experience.")
    ent = EntityProfile("Postgres", "technology", facts=["Primary ACID relational database"])
    write_extracted(
        [i1, i2],
        [ent],
        [],
        vault_dir,
        relationships=[
            Relationship(i1.id, i2.id, "supports"),
            Relationship(i1.id, ent.id, "references"),
        ],
        meta_dir=meta_dir,
    )

    bundle_zip = tmp_path / "penfield-bundle.zip"
    bstats = build_bundle(vault_dir, bundle_zip)
    assert bstats.memories >= 6
    assert bstats.artifacts >= 1
    assert bstats.relationships >= 2
    assert bstats.skipped_ore >= 1

    with zipfile.ZipFile(bundle_zip, "r") as zf:
        assert zf.testzip() is None
        names = set(zf.namelist())
        for req in (
            "manifest.json",
            "memories.jsonl",
            "relationships.jsonl",
            "contexts.jsonl",
            "artifacts.jsonl",
            "documents.jsonl",
        ):
            assert req in names

        manifest = json.loads(zf.read("manifest.json"))
        assert manifest["schema_version"] == "1.0.0"
        assert manifest["source_tenant_id"]

        mems = [
            json.loads(line)
            for line in zf.read("memories.jsonl").decode().splitlines()
            if line.strip()
        ]
        rels = [
            json.loads(line)
            for line in zf.read("relationships.jsonl").decode().splitlines()
            if line.strip()
        ]
        arts = [
            json.loads(line)
            for line in zf.read("artifacts.jsonl").decode().splitlines()
            if line.strip()
        ]
        assert manifest["counts"]["memories"] == len(mems)
        assert manifest["counts"]["relationships"] == len(rels)
        assert manifest["counts"]["artifacts"] == len(arts)
        assert manifest["counts"]["contexts"] == 0
        assert manifest["counts"]["documents"] == 0

        mem_ids = {m["id"] for m in mems}
        for m in mems:
            assert 1 <= len(m["content"]) <= MAX_MEMORY_CHARS
            assert m["memory_type"] in PENFIELD_WRITABLE_TYPES
            assert len(m["tags"]) <= 10
            # Zero raw Ore leaked into Gold-only Penfield bundle!
            assert (m.get("metadata") or {}).get("note_type") not in ORE_NOTE_TYPES
        for r in rels:
            assert r["from_id"] in mem_ids and r["to_id"] in mem_ids
            assert r["from_id"] != r["to_id"]
            assert r["relationship_type"] in VALID_REL_TYPES
            assert r["direction_type"] == "DIRECTED"
        for a in arts:
            entry = "artifacts" + a["path"]
            assert entry in names
            assert zf.getinfo(entry).file_size == a["size_bytes"]

        # Direct validation against official installed penfield_import v2.0.1!
        ref_manifest = penfield_import.validate_zip_manifest(zf)
        assert ref_manifest["counts"]["memories"] == len(mems)
        parsed_notes = penfield_import.parse_vault(vault_dir, penfield_import.DEFAULT_SKIP_DIRS)
        assert len(parsed_notes) >= len(mems)


def test_push_vault_and_bundle_mocked(tmp_path, monkeypatch):
    vault_dir = tmp_path / "vault"
    meta_dir = tmp_path / "meta"
    convs = detect_and_parse(SYN / "claude")
    res = triage(convs, min_signal=-1.0, min_messages=1)
    kept = [(r.conversation, max(r.score, 0.5)) for r in res if r.keep]
    write_vault(kept, convs, res, vault_dir, meta_dir=meta_dir)

    # Add distilled Gold items + non-stub entity + Gold->Gold relationships
    i1 = ExtractedItem("conversation", "Chose Postgres over MongoDB for billing ACID guarantees.")
    i2 = ExtractedItem("fact", "Engineering team has deep Postgres operations experience.")
    ent = EntityProfile("Postgres", "technology", facts=["Primary ACID relational database"])
    write_extracted(
        [i1, i2],
        [ent],
        [],
        vault_dir,
        relationships=[
            Relationship(i1.id, i2.id, "supports"),
            Relationship(i1.id, ent.id, "references"),
        ],
        meta_dir=meta_dir,
    )

    seen_counts: list[dict] = []

    def _fake_run_zip(
        zip_path, client, checkpoint_dir=None, dry_run=False, *, reset=False, client_factory=None
    ):
        with zipfile.ZipFile(zip_path, "r") as zf:
            manifest = penfield_import.validate_zip_manifest(zf)
        seen_counts.append(manifest["counts"])
        return 0

    monkeypatch.setattr(penfield_import, "run_zip_import", _fake_run_zip)

    rc = bridge.push_vault(
        vault_dir,
        base_url="https://api.penfield.app",
        checkpoint_dir=tmp_path / "ckpt",
        reset=True,
    )
    assert rc == 0
    # 2 Tier-0 Gold (native_memory + project) + 2 extracted + 1 entity = 5 Gold memories
    assert seen_counts[0]["memories"] == 5
    assert seen_counts[0]["relationships"] >= 2
