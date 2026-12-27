"""End-to-end validation of Claude + ChatGPT vaults and explicit Penfield bundles:

1. ``obsidian-wikilink-types`` parser + sync frontmatter parity (exact mirror of
   ``src/parser.ts`` + ``src/sync.ts`` ``frontmatterMatchesDesired``).
2. ``penfield_import.py`` vault parser (``parse_vault``) AND ZIP bundle validator
   (``validate_zip_manifest``).
3. Combined Claude + ChatGPT export, ``--skill`` + simulated agent enrichment +
   ``verify --fix --consolidate`` + explicit ``bundle``, and mocked ``extract`` with
   Tier-0 preservation, SHA256 cache, and Pass-2 linking.
4. Zero-LLM core import check (no ``httpx`` required for core pipeline).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

from liberate.cli import main
from liberate.extractors import llm as llm_mod
from liberate.schema import PENFIELD_WRITABLE_TYPES, VALID_REL_TYPES
from liberate.vault_io import read_vault

SYN = Path(__file__).parent / "fixtures" / "synthetic"

# Exact regexes matching obsidian-wikilink-types src/parser.ts & src/sync.ts
_TS_FM_RE = re.compile(r"^---[\s\S]*?\n---(?:\r?\n|$)")
_TS_FENCE_RE = re.compile(r"^(`{3,}|~{3,}).*\n[\s\S]*?\n\1\s*$", re.MULTILINE)
_TS_INLINE_CODE_RE = re.compile(r"`[^`]+`")
_TS_WIKILINK_ALIAS_RE = re.compile(r"\[\[([^\]|]+)\|([^\]]+)\]\]")
_TS_AT_TYPE_RE = re.compile(r"(?:^|\s)@([\w-]+)", re.MULTILINE)


def _assert_obsidian_wikilink_types_parity(vault_dir: Path) -> None:
    """Mirror ``obsidian-wikilink-types/src/sync.ts`` ``frontmatterMatchesDesired`` on all notes."""
    import yaml

    md_files = sorted(vault_dir.rglob("*.md"))
    assert md_files
    for path in md_files:
        raw = path.read_text(encoding="utf-8")
        m = _TS_FM_RE.match(raw)
        assert m, f"Missing frontmatter in {path}"
        fm_text = m.group(0).strip().removeprefix("---").removesuffix("---")
        fm = yaml.safe_load(fm_text) or {}
        assert fm.get("type") in PENFIELD_WRITABLE_TYPES, f"Bad type in {path}: {fm.get('type')}"
        assert isinstance(fm.get("tags"), list) and len(fm["tags"]) <= 10

        body = raw[m.end() :]
        clean_body = _TS_INLINE_CODE_RE.sub("", _TS_FENCE_RE.sub("", body))
        desired: dict[str, list[str]] = {}
        for lm in _TS_WIKILINK_ALIAS_RE.finditer(clean_body):
            target = lm.group(1).strip()
            alias = lm.group(2)
            for tm in _TS_AT_TYPE_RE.finditer(alias):
                rtype = tm.group(1)
                if rtype not in VALID_REL_TYPES:
                    continue
                link_str = f"[[{target}]]"
                lst = desired.setdefault(rtype, [])
                if link_str not in lst:
                    lst.append(link_str)

        # Exact frontmatterMatchesDesired check from sync.ts:
        for key in VALID_REL_TYPES:
            desired_links = desired.get(key)
            current = fm.get(key)
            if desired_links:
                assert isinstance(current, list), f"{path}: frontmatter[{key}] not a list"
                assert set(current) == set(desired_links), (
                    f"{path}: parity mismatch for {key}: fm={current} vs inline={desired_links}"
                )
            else:
                assert key not in fm, f"{path}: orphan frontmatter key {key} missing from body"


def _load_penfield_import():
    try:
        import penfield_import

        return penfield_import
    except ModuleNotFoundError:
        return None


def test_e2e_claude_and_chatgpt_vault_skill_and_explicit_bundle(tmp_path):
    claude_dir = tmp_path / "claude_out"
    cg_dir = tmp_path / "chatgpt_out"

    # 1. Export Claude (default: vault-only, no Penfield ZIP) + --skill + --init-obsidian
    assert (
        main(
            [
                "export",
                str(SYN / "claude"),
                "-o",
                str(claude_dir),
                "--min-signal",
                "-1",
                "--min-messages",
                "1",
                "--skill",
                "--init-obsidian",
            ]
        )
        == 0
    )
    assert (claude_dir / "vault").is_dir()
    assert not (claude_dir / "penfield-bundle.zip").exists()

    # 2. Export ChatGPT into its own fresh destination (with explicit --bundle)
    assert (
        main(
            [
                "export",
                str(SYN / "chatgpt"),
                "-o",
                str(cg_dir),
                "--bundle",
                "--min-signal",
                "-1",
                "--min-messages",
                "1",
            ]
        )
        == 0
    )
    assert (cg_dir / "vault").is_dir()
    assert (cg_dir / "penfield-bundle.zip").is_file()

    vault_dir = claude_dir / "vault"
    bundle_zip = claude_dir / "penfield-bundle.zip"
    notes = read_vault(vault_dir)
    assert {n.source for n in notes if n.source} == {"claude"}
    note_types = {n.note_type for n in notes}
    assert {"native_memory", "project", "project_doc", "artifact"}.issubset(note_types)
    cg_types = {n.note_type for n in read_vault(cg_dir / "vault")}
    assert "custom_instructions" in cg_types

    # 3. Validate obsidian-wikilink-types parity across every note in both vaults
    _assert_obsidian_wikilink_types_parity(vault_dir)
    _assert_obsidian_wikilink_types_parity(cg_dir / "vault")

    # 4. Explicit `bundle` builds Gold-only penfield-bundle.zip validated by penfield_import
    assert main(["bundle", str(claude_dir), "-o", str(bundle_zip)]) == 0
    ref = _load_penfield_import()
    with zipfile.ZipFile(bundle_zip, "r") as zf:
        pre_mems = [
            json.loads(line)
            for line in zf.read("memories.jsonl").decode().splitlines()
            if line.strip()
        ]
        assert len(pre_mems) == 2
        for m in pre_mems:
            nt = (m.get("metadata") or {}).get("note_type", "")
            assert nt not in ("conversation", "design_chat", "artifact", "project_doc")
        if ref is not None:
            parsed = ref.parse_vault(vault_dir, ref.DEFAULT_SKIP_DIRS)
            assert len(parsed) >= 5
            manifest = ref.validate_zip_manifest(zf)
            assert manifest["counts"]["memories"] == len(pre_mems)

    # 5. Simulate Skill-mode agent adding distilled notes + cross-chat edge, then verify & bundle
    dec_dir = vault_dir / "extracted" / "decisions"
    dec_dir.mkdir(parents=True, exist_ok=True)
    (dec_dir / "initial-storage-choice.md").write_text(
        "---\nid: dec-1\ntype: conversation\nnote_type: decision\ntitle: Initial Storage Choice\n"
        "tags: [storage]\n---\n\n# Initial Storage Choice\n\nStarted with SQLite.\n",
        encoding="utf-8",
    )
    (dec_dir / "migrated-to-postgres.md").write_text(
        "---\nid: dec-2\ntype: decision\nnote_type: decision\ntitle: Migrated to Postgres\n"
        "tags: [Storage_DB, Postgres]\n---\n\n# Migrated to Postgres\n\n"
        "Moved from SQLite to Postgres.\n\n"
        "## Relationships\n\n"
        "- → [[initial-storage-choice|Initial Storage Choice @supersedes]]\n",
        encoding="utf-8",
    )

    assert main(["consolidate", str(claude_dir)]) == 0
    assert main(["bundle", str(claude_dir), "-o", str(bundle_zip)]) == 0

    _assert_obsidian_wikilink_types_parity(vault_dir)
    if ref is not None:
        with zipfile.ZipFile(bundle_zip, "r") as zf:
            manifest2 = ref.validate_zip_manifest(zf)
            assert manifest2["counts"]["memories"] == len(pre_mems) + 2
            rels = [
                json.loads(line)
                for line in zf.read("relationships.jsonl").decode().splitlines()
                if line.strip()
            ]
            assert any(r["relationship_type"] == "supersedes" for r in rels)


def test_e2e_extract_preserves_tier0_uses_cache_and_pass2(tmp_path, monkeypatch):
    out_dir = tmp_path / "extracted_out"
    calls = {"pass1": 0, "pass2": 0}

    class _MockProvider(llm_mod.LLMProvider):
        name = "mock"
        default_model = "mock-1"

        def extract(self, system_prompt: str, content: str) -> str:
            if "cross-conversation knowledge-graph linker" in system_prompt:
                calls["pass2"] += 1
                ids = re.findall(r"^\[([a-f0-9]+)\]", content, re.MULTILINE)
                if len(ids) >= 2:
                    return json.dumps(
                        {
                            "relationships": [
                                {
                                    "from": ids[1],
                                    "to": ids[0],
                                    "type": "updates",
                                    "confidence": 0.9,
                                }
                            ]
                        }
                    )
                return json.dumps({"relationships": []})
            calls["pass1"] += 1
            title = content.split("TITLE: ", 1)[1].split("\n", 1)[0]
            return json.dumps(
                {
                    "decisions": [
                        {
                            "content": (
                                f"In {title}, we standardized on Postgres for durable storage."
                            ),
                            "importance": 0.85,
                        }
                    ],
                    "entities": [
                        {"name": "Postgres", "type": "technology", "facts": ["Primary DB"]}
                    ],
                }
            )

    monkeypatch.setattr(llm_mod, "get_provider", lambda *_a, **_k: _MockProvider())

    rc1 = main(
        [
            "extract",
            str(SYN / "claude"),
            "-o",
            str(out_dir),
            "--bundle",
            "--min-signal",
            "-1",
            "--min-messages",
            "1",
            "--concurrency",
            "1",
            "--yes",
        ]
    )
    assert rc1 == 0
    assert calls["pass1"] >= 2
    assert calls["pass2"] >= 1

    # Re-running extract on an existing vault reuses SHA256 cache (ZERO new LLM calls on Pass 2!)
    vault_dir = out_dir / "vault"
    prev_p2 = calls["pass2"]
    rc2 = main(
        [
            "extract",
            str(vault_dir),
            "--min-signal",
            "-1",
            "--min-messages",
            "1",
            "--concurrency",
            "1",
            "--yes",
        ]
    )
    assert rc2 == 0
    assert calls["pass2"] == prev_p2
    # Repeat raw export into occupied completed destination is refused!
    import pytest

    with pytest.raises(SystemExit, match="refusing occupied destination"):
        main(["extract", str(SYN / "claude"), "-o", str(out_dir), "--yes"])

    bundle_zip = out_dir / "penfield-bundle.zip"
    notes = read_vault(vault_dir)
    note_types = {n.note_type for n in notes}
    # Tier-0 crown jewels NEVER dropped in extract mode!
    assert {"native_memory", "project", "project_doc", "decision", "entity"}.issubset(note_types)

    _assert_obsidian_wikilink_types_parity(vault_dir)
    ref = _load_penfield_import()
    if ref is not None:
        with zipfile.ZipFile(bundle_zip, "r") as zf:
            ref.validate_zip_manifest(zf)
            rels = [
                json.loads(line)
                for line in zf.read("relationships.jsonl").decode().splitlines()
                if line.strip()
            ]
            assert any(r["relationship_type"] == "updates" for r in rels)


def test_zero_llm_core_imports_without_httpx():
    """Core zero-LLM modules must remain pyyaml-only (no httpx import on startup)."""
    code = (
        "import sys; sys.modules['httpx'] = None; "
        "import liberate.cli, liberate.schema, liberate.vault_io, "
        "liberate.verify, liberate.inspect_cmd, liberate.output.vault, "
        "liberate.output.bundle, liberate.output.report, liberate.output.skill; "
        "print('ok')"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert res.stdout.strip() == "ok"
