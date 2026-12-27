"""Extract-mode tests: provider registry, response parsing, consolidation (no network)."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from unittest import mock

import httpx
import pytest

from liberate.cli import main
from liberate.extractors.budget import BudgetTracker
from liberate.extractors.cache import ExtractCache
from liberate.extractors.consolidate import consolidate
from liberate.extractors.extract import (
    Entity,
    ExtractedItem,
    ExtractionResult,
    conversations_from_vault,
    extract_conversation,
    extract_conversations,
    link_cross_conversation,
    parse_response,
)
from liberate.extractors.llm import (
    _OLLAMA_CTX_CACHE,
    ClaudeCLIProvider,
    LLMProvider,
    OllamaProvider,
    OpenAIProvider,
    OpenRouterProvider,
    get_provider,
)
from liberate.extractors.triage import triage
from liberate.output.vault import write_extracted, write_vault
from liberate.parsers.base import NormalizedConversation, NormalizedMessage
from liberate.vault_io import read_vault


def test_provider_registry_defaults():
    assert isinstance(get_provider("openrouter"), OpenRouterProvider)
    assert get_provider("openrouter").default_model == "deepseek/deepseek-chat"
    assert get_provider("openai").default_model == "gpt-4o-mini"
    assert get_provider("openrouter", "x/y").model == "x/y"
    with pytest.raises(ValueError):
        get_provider("nope")


def test_parse_response_categories():
    raw = json.dumps(
        {
            "skip_reason": None,
            "decisions": [{"content": "Chose Postgres for durability", "importance": 0.8}],
            "facts": [{"content": "Team has 3 engineers"}],
            "corrections": [{"wrong": "Mongo scales here", "right": "Postgres fits better"}],
            "entities": [{"name": "Postgres", "type": "tool", "facts": ["ACID"]}],
        }
    )
    res = parse_response(raw, "c1")
    types = sorted(i.type for i in res.items)
    assert "conversation" in types and "fact" in types and "correction" in types
    assert res.entities[0].name == "Postgres"


def test_parse_response_lenient_json_in_prose():
    raw = 'Here is the result:\n{"facts": [{"content": "x"}]}\nDone.'
    res = parse_response(raw, "c1")
    assert len(res.items) == 1


def test_parse_response_skip_reason():
    res = parse_response(json.dumps({"skip_reason": "casual chat"}), "c1")
    assert res.skip_reason == "casual chat"
    assert res.items == []


class _FakeProvider(LLMProvider):
    name = "fake"
    default_model = "fake-1"

    def extract(self, system_prompt, content):
        return json.dumps(
            {
                "facts": [
                    {
                        "content": (
                            "Team standardized on PostgreSQL for primary transactional storage."
                        )
                    }
                ],
                "entities": [{"name": "Acme", "type": "company", "facts": ["b2b"]}],
            }
        )


def test_extract_conversation_with_fake_provider():
    conv = NormalizedConversation(
        id="c1",
        source="chatgpt",
        title="t",
        created_at="",
        updated_at="",
        messages=[NormalizedMessage("user", "hi"), NormalizedMessage("assistant", "hello")],
    )
    res = extract_conversation(conv, _FakeProvider())
    assert any(
        i.content == "Team standardized on PostgreSQL for primary transactional storage."
        for i in res.items
    )
    assert res.entities[0].name == "Acme"


def test_consolidate_dedup_and_entities():
    r1 = ExtractionResult("c1")
    r2 = ExtractionResult("c2")
    from liberate.extractors.extract import Entity, ExtractedItem

    r1.items = [ExtractedItem("fact", "Same fact")]
    r2.items = [ExtractedItem("fact", "same fact"), ExtractedItem("fact", "unique")]
    r1.entities = [Entity("Acme", "company", ["b2b"])]
    r2.entities = [
        Entity("Acme", "company", ["saas"]),
        Entity("Acmee", "company", ["startup"]),
        Entity("EmptyStub", "tool", []),
    ]
    cons = consolidate([r1, r2])
    assert len(cons.items) == 2  # "same fact" deduped
    acme = [e for e in cons.entities if e.name == "Acme"][0]
    assert acme.conversation_count == 2 and set(acme.facts) == {"b2b", "saas"}
    assert not any(e.name == "EmptyStub" for e in cons.entities)  # empty stub pruned
    assert any(m["a"].lower().startswith("acme") for m in cons.merge_candidates)  # fuzzy flagged


def test_parse_response_relationships():
    raw = json.dumps(
        {
            "decisions": [{"content": "Chose Postgres for billing"}],
            "facts": [{"content": "Team already knows SQL"}],
            "relationships": [
                {"from": "decisions[0]", "to": "facts[0]", "type": "supports"},
                {"from": "decisions[0]", "to": "facts[0]", "type": "not_a_real_type"},
            ],
        }
    )
    res = parse_response(raw, "c1")
    assert len(res.relationships) == 1  # invalid type dropped
    r = res.relationships[0]
    ids = {i.id for i in res.items}
    assert r.from_id in ids and r.to_id in ids and r.type == "supports"


def test_consolidate_adds_entity_references():
    from liberate.extractors.extract import Entity, ExtractedItem

    r = ExtractionResult("c1")
    r.items = [ExtractedItem("fact", "We migrated to Postgres for ACID guarantees")]
    r.entities = [Entity("Postgres", "technology", ["ACID relational database"])]
    cons = consolidate([r])
    refs = [x for x in cons.relationships if x.type == "references"]
    assert refs and refs[0].from_id == cons.items[0].id
    assert refs[0].to_id == cons.entities[0].id


def test_write_extracted_emits_relationship_wikilinks(tmp_path):
    import glob

    import yaml

    from liberate.extractors.extract import ExtractedItem, Relationship
    from liberate.output.vault import write_extracted
    from liberate.vault_io import build_inline_relationship_map

    a = ExtractedItem("conversation", "Chose Postgres for billing durability")
    b = ExtractedItem("fact", "Team already knows SQL well")
    write_extracted([a, b], [], [], tmp_path, relationships=[Relationship(a.id, b.id, "supports")])
    files = glob.glob(str(tmp_path / "extracted" / "decisions" / "*.md"))
    assert len(files) == 1
    raw = open(files[0], encoding="utf-8").read()
    assert not files[0].endswith(f"{a.id}.md")  # human-readable slug, not hex hash
    fm = yaml.safe_load(raw.split("---\n", 2)[1])
    assert fm["id"] == a.id
    assert fm["type"] == "conversation"
    assert fm["note_type"] == "decision"
    assert len(fm["supports"]) == 1
    target_slug = fm["supports"][0].strip("[]")
    # Dual-write parity: inline ## Relationships must match frontmatter exactly
    body = raw.split("---\n", 2)[2]
    assert "## Relationships" in body
    assert build_inline_relationship_map(body) == {"supports": [target_slug]}


def test_extract_conversations_concurrent_order_and_count():
    """Concurrent extraction returns one result per conversation, in input order."""
    from liberate.extractors.extract import extract_conversations
    from liberate.extractors.llm import LLMProvider
    from liberate.parsers.base import NormalizedConversation, NormalizedMessage

    class _P(LLMProvider):
        name = "t"
        default_model = "t"

        def extract(self, system_prompt, content):
            title = content.split("TITLE: ", 1)[1].split("\n", 1)[0]
            return json.dumps(
                {
                    "facts": [
                        {
                            "content": (
                                f"Durable architecture decision recorded for thread number {title}."
                            )
                        }
                    ]
                }
            )

    convs = [
        NormalizedConversation(
            id=f"c{i}",
            source="chatgpt",
            title=str(i),
            created_at="",
            updated_at="",
            messages=[NormalizedMessage("user", "hi")],
        )
        for i in range(12)
    ]
    done = []
    res = extract_conversations(
        convs, _P(), prompt="x", concurrency=4, on_done=lambda: done.append(1)
    )
    assert len(res) == 12 and len(done) == 12
    for i, r in enumerate(res):  # order preserved
        assert any(
            it.content == f"Durable architecture decision recorded for thread number {i}."
            for it in r.items
        )


def test_provider_retries_429_then_succeeds(monkeypatch):
    import time

    from liberate.extractors.llm import OpenRouterProvider

    monkeypatch.setattr(time, "sleep", lambda *_: None)
    calls = {"n": 0}

    def fake_post(url, **kw):
        calls["n"] += 1
        req = httpx.Request("POST", url)
        if calls["n"] == 1:
            return httpx.Response(429, headers={"retry-after": "0"}, json={}, request=req)
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]}, request=req)

    monkeypatch.setattr(httpx, "post", fake_post)
    assert OpenRouterProvider(api_key="k").extract("sys", "content") == "{}"
    assert calls["n"] == 2  # retried once after the 429


def test_provider_4xx_is_fatal_no_retry(monkeypatch):
    import time

    from liberate.extractors.llm import OpenRouterProvider

    monkeypatch.setattr(time, "sleep", lambda *_: None)
    calls = {"n": 0}

    def fake_post(url, **kw):
        calls["n"] += 1
        return httpx.Response(
            400, json={"error": "bad request"}, request=httpx.Request("POST", url)
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    with pytest.raises(RuntimeError, match="HTTP 400 from openrouter: bad request"):
        OpenRouterProvider(api_key="k").extract("sys", "content")
    assert calls["n"] == 1  # 4xx not retried


class _CountingProvider(LLMProvider):
    name = "counting"
    default_model = "test-model"

    def __init__(self, responses: list[str] | None = None):
        super().__init__()
        self.calls = 0
        self._responses = responses or []

    def extract(self, system_prompt: str, content: str) -> str:
        idx = self.calls
        self.calls += 1
        if idx < len(self._responses):
            return self._responses[idx]
        return json.dumps(
            {
                "decisions": [
                    {
                        "content": (
                            f"Decision from call {idx} about standardizing on Postgres for billing."
                        ),
                        "importance": 0.9,
                    }
                ],
                "entities": [{"name": "Postgres", "type": "technology", "facts": ["RDBMS"]}],
            }
        )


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


def test_extract_cache_hits_on_rerun(tmp_path):
    cache = ExtractCache(tmp_path / "meta" / ".extract-cache")
    conv = NormalizedConversation(
        id="conv-cache-1",
        source="claude",
        title="Cache Test",
        created_at="2026-01-10T00:00:00Z",
        updated_at="2026-01-10T00:00:00Z",
        messages=[NormalizedMessage("user", "We decided to use Postgres")],
    )
    prov = _CountingProvider()
    res1 = extract_conversations([conv], prov, cache=cache, concurrency=1)
    assert prov.calls == 1
    assert res1[0].from_cache is False
    assert res1[0].items[0].source_conversation_id == "conv-cache-1"
    assert res1[0].items[0].note_type == "decision"

    # Second run must hit disk cache with ZERO LLM calls
    res2 = extract_conversations([conv], prov, cache=cache, concurrency=1)
    assert prov.calls == 1
    assert res2[0].from_cache is True
    assert res2[0].items[0].content == res1[0].items[0].content


def test_ollama_num_ctx_auto_detect_and_chunk_size(monkeypatch):
    _OLLAMA_CTX_CACHE.clear()

    def fake_post(url, **kw):
        assert url.endswith("/api/show")
        req = httpx.Request("POST", url)
        return httpx.Response(
            200,
            json={"parameters": "temperature 0.7\nnum_ctx 4096\n"},
            request=req,
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    prov = OllamaProvider(model="qwen2.5:7b")
    assert prov.detect_context_tokens() == 4096
    # 4096 * 0.75 * 3 = 9216 chars (safe for 4k context window, NOT 180k!)
    assert prov.get_chunk_chars() == 9216


def test_pass2_cross_conversation_linking_and_cache(tmp_path):
    cache = ExtractCache(tmp_path / ".extract-cache")
    i1 = ExtractedItem(
        "conversation",
        "Adopted Postgres 15 for analytics in Q1.",
        source_conversation_id="c1",
        created_at="2026-01-01T00:00:00Z",
    )
    i2 = ExtractedItem(
        "conversation",
        "Upgraded to Postgres 16 for logical replication in Q2.",
        source_conversation_id="c2",
        created_at="2026-04-01T00:00:00Z",
    )
    ent = Entity("Postgres", "technology")

    resp = json.dumps(
        {"relationships": [{"from": i2.id, "to": i1.id, "type": "supersedes", "confidence": 0.92}]}
    )
    prov = _CountingProvider([resp])

    rels1 = link_cross_conversation([i1, i2], [ent], prov, cache=cache, concurrency=1)
    assert prov.calls == 1
    assert len(rels1) == 1
    assert rels1[0].from_id == i2.id
    assert rels1[0].to_id == i1.id
    assert rels1[0].type == "supersedes"

    # Re-run hits Pass-2 cache
    rels2 = link_cross_conversation([i1, i2], [ent], prov, cache=cache, concurrency=1)
    assert prov.calls == 1
    assert len(rels2) == 1


def test_two_level_entity_normalization_preserves_people_safety():
    r1 = ExtractionResult(
        "c1",
        items=[ExtractedItem("fact", "We run Next.js and Postgres with Alex.")],
        entities=[
            Entity("Next.js", "technology", ["React framework"]),
            Entity("Postgres", "technology", ["Primary DB"]),
            Entity("Alex", "person", ["Backend"]),
        ],
    )
    r2 = ExtractionResult(
        "c2",
        items=[ExtractedItem("fact", "NextJS pairs well with PostgreSQL and Alex Smith.")],
        entities=[
            Entity("NextJS", "technology", ["SSR"]),
            Entity("PostgreSQL", "technology", ["ACID"]),
            Entity("Alex Smith", "person", ["Infra"]),
        ],
    )
    cons = consolidate([r1, r2])
    names = {e.name for e in cons.entities}
    # Non-person technical variants merged cleanly
    assert len([e for e in cons.entities if e.type == "technology"]) == 2
    # Person entities NEVER auto-merged (ADR-0006)
    assert "Alex" in names and "Alex Smith" in names


def test_extracted_provenance_links_back_to_vault_conversation(tmp_path):
    vault_dir = tmp_path / "vault"
    conv = NormalizedConversation(
        id="conv-prov-1",
        source="claude",
        title="Billing Database Architecture",
        created_at="2026-02-01T00:00:00Z",
        updated_at="2026-02-01T00:00:00Z",
        messages=[
            NormalizedMessage("user", "We decided to use Postgres for billing."),
            NormalizedMessage("assistant", "Solid choice for ACID."),
        ],
        message_count=2,
        user_word_count=7,
        assistant_word_count=4,
    )
    t_res = triage([conv], min_signal=-1.0, min_messages=1)
    write_vault([(conv, 0.8)], [conv], t_res, vault_dir, meta_dir=tmp_path / "meta")

    # Round-trip conversations_from_vault
    vault_convs = conversations_from_vault(vault_dir)
    assert len(vault_convs) == 1 and vault_convs[0].id == "conv-prov-1"

    item = ExtractedItem(
        "conversation",
        "Decided to use Postgres for billing ACID guarantees.",
        source_conversation_id="conv-prov-1",
        source="claude",
    )
    write_extracted([item], [], [], vault_dir, meta_dir=tmp_path / "meta", write_reports=True)

    notes = {n.id: n for n in read_vault(vault_dir)}
    dec_note = notes[item.id]
    conv_note = notes["conv-prov-1"]
    assert dec_note.frontmatter["source_conversation"] == f"[[{conv_note.slug}]]"
    # Provenance stays in frontmatter only (never pollutes Graph View with raw conv mega-hubs!)
    assert conv_note.slug not in dec_note.relationships.get("references", [])
    assert dec_note.relationships == dec_note.inline_relationships


def test_claude_cli_provider_sandboxes_and_refuses_unsupported_cli():
    captured: list[dict] = []

    def fake_run(cmd, **kwargs):
        if cmd == ["claude", "--help"]:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=(
                    "--tools --strict-mcp-config --setting-sources "
                    "--disable-slash-commands --no-session-persistence"
                ),
                stderr="",
            )
        cwd = kwargs.get("cwd")
        assert cwd is not None and cwd != os.getcwd()
        assert list(Path(cwd).iterdir()) == []
        captured.append({"cmd": list(cmd), "cwd": cwd})
        return subprocess.CompletedProcess(cmd, 0, stdout='{"facts":[]}', stderr="")

    with mock.patch("subprocess.run", side_effect=fake_run):
        prov = ClaudeCLIProvider()
        res = prov.extract("system", "untrusted chat text")
    assert res == '{"facts":[]}'
    assert len(captured) == 1
    cmd = captured[0]["cmd"]
    assert "--tools" in cmd and cmd[cmd.index("--tools") + 1] == ""
    assert "--strict-mcp-config" in cmd
    assert "--setting-sources" in cmd and cmd[cmd.index("--setting-sources") + 1] == ""
    assert "--disable-slash-commands" in cmd
    assert "--no-session-persistence" in cmd

    # Missing lockdown flags -> MUST refuse cleanly!
    def old_cli_help(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout="--model --system-prompt -p", stderr="")

    with mock.patch("subprocess.run", side_effect=old_cli_help):
        old_prov = ClaudeCLIProvider()
        with pytest.raises(RuntimeError, match="required sandbox flags"):
            old_prov.validate_credentials()


def test_remote_ollama_requires_confirmation_while_loopback_is_local(tmp_path, monkeypatch, capsys):
    for url in ("http://localhost:11434", "http://127.0.0.1:11434", "http://[::1]:11434"):
        monkeypatch.setenv("OLLAMA_BASE_URL", url)
        assert OllamaProvider().is_local_loopback() is True

    monkeypatch.setenv("OLLAMA_BASE_URL", "https://gpu.example.com:11434")
    prov = OllamaProvider()
    assert prov.is_local_loopback() is False
    assert prov.target_host() == "gpu.example.com:11434"

    # Non-interactive extract against remote Ollama without --yes MUST fail with host shown
    src = tmp_path / "cg_ol"
    src.mkdir()
    conv = _cg_conv(
        "c1",
        "Ollama Test",
        [
            _cg_msg(
                "u1",
                "root",
                "user",
                "We decided to use PostgreSQL for production data because we need ACID "
                "transactions, pgvector support, and reliable point-in-time recovery. " * 4,
                ts=1.0,
            ),
            _cg_msg(
                "a1",
                "u1",
                "assistant",
                "PostgreSQL is a strong relational choice with mature streaming replication, "
                "partitioning, and indexing options for production workloads. " * 4,
                ts=2.0,
            ),
            _cg_msg(
                "u2",
                "a1",
                "user",
                "Let's also standardize on connection pooling via PgBouncer in transaction mode.",
                ts=3.0,
            ),
            _cg_msg(
                "a2",
                "u2",
                "assistant",
                "Confirmed: PgBouncer transaction pooling pairs cleanly with PostgreSQL.",
                ts=4.0,
            ),
        ],
    )
    (src / "conversations-000.json").write_text(json.dumps([conv]), encoding="utf-8")

    with mock.patch("sys.stdin.isatty", return_value=False):
        with pytest.raises(SystemExit) as exc:
            main(
                [
                    "extract",
                    str(src),
                    "-o",
                    str(tmp_path / "out_ol"),
                    "--llm-provider",
                    "ollama",
                ]
            )
    err_out = capsys.readouterr().err + str(exc.value)
    assert "gpu.example.com:11434" in err_out
    assert "free (local)" not in err_out


def test_consolidate_650_entities_fast_and_accurate(capsys):
    prefixes = [
        "Aurora",
        "Boreal",
        "Cobalt",
        "Delta",
        "Ember",
        "Falcon",
        "Granite",
        "Harbor",
        "Indigo",
        "Jasper",
        "Kestrel",
        "Lumen",
        "Marble",
        "Nimbus",
        "Obsidian",
        "Pinnacle",
        "Quartz",
        "Redwood",
        "Solstice",
        "Timber",
        "Umbra",
        "Vertex",
        "Willow",
        "Xenon",
        "Yarrow",
        "Zephyr",
    ]
    domains = [
        "Ledger",
        "Broker",
        "Proxy",
        "Router",
        "Vault",
        "Indexer",
        "Scheduler",
        "Crawler",
        "Monitor",
        "Gateway",
        "Planner",
        "Cache",
        "Engine",
        "Queue",
        "Worker",
        "Parser",
        "Bridge",
        "Relay",
        "Store",
        "Daemon",
        "Compiler",
        "Tracker",
        "Signer",
        "Verifier",
        "Collector",
    ]
    results: list[ExtractionResult] = []
    for i in range(650):
        ename = f"{prefixes[i % len(prefixes)]}{domains[(i // len(prefixes)) % len(domains)]}{i}"
        results.append(
            ExtractionResult(
                conversation_id=f"conv-{i}",
                items=[
                    ExtractedItem(
                        type="fact",
                        content=f"Component {ename} handles shard {i} traffic reliably.",
                        source_conversation_id=f"conv-{i}",
                    )
                ],
                entities=[Entity(name=ename, type="tool", facts=[f"Handles shard {i}"])],
            )
        )
    # Add a deliberate near-duplicate entity name pair to verify fuzzy matching still finds it
    results.append(
        ExtractionResult(
            conversation_id="conv-fuzzy",
            items=[],
            entities=[
                Entity(name="KubernetesClusterProd", type="tool", facts=["Prod cluster"]),
                Entity(name="KubernetesClusterProds", type="tool", facts=["Prod cluster typo"]),
            ],
        )
    )

    t0 = time.monotonic()
    cons = consolidate(results)
    elapsed = time.monotonic() - t0
    err = capsys.readouterr().err

    assert elapsed < 3.0, f"Consolidation of 652 entities took too long: {elapsed:.2f}s"
    assert len(cons.entities) == 652
    assert len(cons.relationships) >= 650
    assert any(
        {mc["a"], mc["b"]} == {"KubernetesClusterProd", "KubernetesClusterProds"}
        for mc in cons.merge_candidates
    )
    assert "consolidating" in err


def test_multi_chunk_chat_caches_individual_chunks_across_cap_resume(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-" + "chunk-cache-1234")
    # Build an exact 6-chunk conversation with chunk_chars=2500
    lines = [
        f"Decision detail line {i:03d}: " + ("architectural constraint " * 4) for i in range(96)
    ]
    conv = NormalizedConversation(
        id="c-6chunks",
        source="chatgpt",
        title="Very Long 6-Chunk Chat",
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T00:00:00Z",
        messages=[NormalizedMessage(role="user", content="\n".join(lines))],
        message_count=1,
    )
    from liberate.extractors.extract import _chunks, render_conversation

    n_chunks = len(_chunks(render_conversation(conv), 2500))
    assert n_chunks == 6

    cache = ExtractCache(tmp_path / ".extract-cache")
    total_http_calls = [0]

    class _OK:
        status_code = 200
        headers: dict[str, str] = {}
        text = ""

        def __init__(self, idx: int) -> None:
            self._idx = idx

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            payload = {
                "skip_reason": None,
                "facts": [
                    {
                        "title": f"Chunk Fact {self._idx}",
                        "content": (
                            f"Verified durable outcome from chunk number {self._idx} "
                            "with full context."
                        ),
                        "importance": 0.75,
                        "confidence": 0.85,
                        "tags": ["chunked"],
                    }
                ],
                "entities": [],
                "relationships": [],
            }
            return {
                "choices": [{"message": {"content": json.dumps(payload)}}],
                "usage": {"prompt_tokens": 200, "completion_tokens": 50},
            }

    def _fake_post(url, *, headers=None, json=None, timeout=None):  # noqa: A002
        total_http_calls[0] += 1
        return _OK(total_http_calls[0])

    # Run 1: --max-calls 2 -> runs chunks 1-2, caches both, stops cleanly on chunk 3 (no partials!)
    prov1 = OpenAIProvider(model="gpt-4o-mini")
    prov1.budget = BudgetTracker(max_calls=2)
    with mock.patch("httpx.post", side_effect=_fake_post):
        res1 = extract_conversation(conv, prov1, "prompt", cache=cache, chunk_chars=2500)
    assert res1.budget_exceeded is True
    assert res1.items == []
    assert total_http_calls[0] == 2

    # Run 2: --max-calls 2 -> hits cache on chunks 1-2, runs chunks 3-4, stops cleanly on chunk 5!
    prov2 = OpenAIProvider(model="gpt-4o-mini")
    prov2.budget = BudgetTracker(max_calls=2)
    with mock.patch("httpx.post", side_effect=_fake_post):
        res2 = extract_conversation(conv, prov2, "prompt", cache=cache, chunk_chars=2500)
    assert res2.budget_exceeded is True
    assert res2.items == []
    assert total_http_calls[0] == 4

    # Run 3: --max-calls 6 -> hits cache on chunks 1-4, runs chunks 5-6 -> 6 total LLM requests!
    prov3 = OpenAIProvider(model="gpt-4o-mini")
    prov3.budget = BudgetTracker(max_calls=6)
    with mock.patch("httpx.post", side_effect=_fake_post):
        res3 = extract_conversation(conv, prov3, "prompt", cache=cache, chunk_chars=2500)
    assert res3.budget_exceeded is False
    assert res3.error is None
    assert len(res3.items) == 6
    assert total_http_calls[0] == 6  # ZERO repeated calls across all 3 capped runs!


def test_cloud_chunk_size_48k_and_cjk_token_bound_consistent_with_inspect():
    from liberate.extractors.budget import estimate_tokens
    from liberate.extractors.extract import _chunks, render_conversation
    from liberate.extractors.llm import DEFAULT_CLOUD_CHUNK_CHARS, OpenRouterProvider
    from liberate.inspect_cmd import estimate_llm_costs
    from liberate.parsers.base import NormalizedConversation, NormalizedMessage

    assert DEFAULT_CLOUD_CHUNK_CHARS == 48_000
    assert OpenRouterProvider(api_key="dummy").get_chunk_chars() == 48_000

    # 1. 140k-char English conversation splits into >= 3 chunks, all safely <= 48k chars
    long_en = NormalizedConversation(
        id="long-en",
        source="chatgpt",
        title="Long English Engineering Thread",
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T01:00:00Z",
        messages=[
            NormalizedMessage(
                role="user" if i % 2 == 0 else "assistant",
                content=f"Turn {i}: " + ("architecture decision detail " * 35),
            )
            for i in range(150)
        ],
    )
    rendered_en = render_conversation(long_en)
    assert len(rendered_en) > 130_000
    en_chunks = _chunks(rendered_en, DEFAULT_CLOUD_CHUNK_CHARS)
    assert len(en_chunks) >= 3
    for ch in en_chunks:
        assert len(ch) <= DEFAULT_CLOUD_CHUNK_CHARS
        assert estimate_tokens(ch) <= 17_000
    est_en = estimate_llm_costs([long_en], include_pass2=False)
    assert est_en["estimated_pass1_calls"] == len(en_chunks)

    # 2. 40k-char CJK conversation (~60k tokens!) ALSO splits to fit 32k context upstreams
    long_cjk = NormalizedConversation(
        id="long-cjk",
        source="claude",
        title="CJK Architecture Discussion",
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T01:00:00Z",
        messages=[
            NormalizedMessage(
                role="user" if i % 2 == 0 else "assistant",
                content=f"第{i}轮：" + ("系统架构决策记录数据库索引设计方案" * 25),
            )
            for i in range(100)
        ],
    )
    rendered_cjk = render_conversation(long_cjk)
    assert len(rendered_cjk) < DEFAULT_CLOUD_CHUNK_CHARS
    assert estimate_tokens(rendered_cjk) > 40_000
    cjk_chunks = _chunks(rendered_cjk, DEFAULT_CLOUD_CHUNK_CHARS)
    assert len(cjk_chunks) >= 4
    for ch in cjk_chunks:
        assert estimate_tokens(ch) <= 17_000
    est_cjk = estimate_llm_costs([long_cjk], include_pass2=False)
    assert est_cjk["estimated_pass1_calls"] == len(cjk_chunks)


def test_llm_http_error_body_surfaced_sanitized_and_cli_prints_error_summary(
    tmp_path, monkeypatch, capsys
):
    import httpx

    from liberate.extractors.llm import OpenRouterProvider

    # 1. OpenRouter JSON error with nested upstream DeepInfra raw error surfaces cleanly
    raw_upstream = json.dumps(
        {
            "error": {
                "message": (
                    "The sum of prompt length (33010.0), query length (0) "
                    "should not exceed max_num_tokens (32768)"
                )
            }
        }
    )

    def fake_post_400(url, **kw):
        return httpx.Response(
            400,
            json={
                "error": {
                    "message": "Provider returned error",
                    "code": 400,
                    "metadata": {"provider_name": "DeepInfra", "raw": raw_upstream},
                }
            },
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", fake_post_400)
    with pytest.raises(RuntimeError) as exc_400:
        OpenRouterProvider(api_key="sk-" + "or-v1-" + "testkey00000001").extract("sys", "hello")
    msg_400 = str(exc_400.value)
    assert "HTTP 400 from openrouter:" in msg_400
    assert "DeepInfra" in msg_400
    assert "max_num_tokens (32768)" in msg_400

    # 2. Secret API key echoed in provider error body is strictly redacted
    fake_secret = "sk-" + "or-v1-" + "secretleak999999"

    def fake_post_401(url, **kw):
        return httpx.Response(
            401,
            json={"error": {"message": f"Invalid API key provided: {fake_secret}"}},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", fake_post_401)
    with pytest.raises(RuntimeError) as exc_401:
        OpenRouterProvider(api_key=fake_secret).extract("sys", "hello")
    msg_401 = str(exc_401.value)
    assert "HTTP 401 from openrouter:" in msg_401
    assert fake_secret not in msg_401
    assert "<redacted>" in msg_401

    # 3. CLI _run_extract_pipeline prints concise deduplicated error summary to stderr
    src = tmp_path / "src_err_cli"
    src.mkdir()
    convs = [
        {
            "id": f"c-err-{i}",
            "title": f"Error Chat {i}",
            "create_time": 1700000000.0 + i * 10,
            "update_time": 1700000005.0 + i * 10,
            "current_node": "a1",
            "mapping": {
                "root": {"id": "root", "parent": None, "children": ["u1"], "message": None},
                "u1": {
                    "id": "u1",
                    "parent": "root",
                    "children": ["a1"],
                    "message": {
                        "id": "u1",
                        "author": {"role": "user"},
                        "create_time": 1.0,
                        "content": {
                            "content_type": "text",
                            "parts": ["Decided on PostgreSQL for ACID transactions in billing."],
                        },
                        "metadata": {},
                    },
                },
                "a1": {
                    "id": "a1",
                    "parent": "u1",
                    "children": [],
                    "message": {
                        "id": "a1",
                        "author": {"role": "assistant"},
                        "create_time": 2.0,
                        "content": {
                            "content_type": "text",
                            "parts": ["Good choice; PostgreSQL handles MVCC cleanly."],
                        },
                        "metadata": {},
                    },
                },
            },
        }
        for i in range(2)
    ]
    (src / "conversations-000.json").write_text(json.dumps(convs), encoding="utf-8")

    monkeypatch.setattr(httpx, "post", fake_post_400)
    monkeypatch.setenv("OPENROUTER_API_KEY", fake_secret)
    out_err = tmp_path / "out_err"
    rc = main(
        [
            "extract",
            str(src),
            "-o",
            str(out_err),
            "--llm-provider",
            "openrouter",
            "--min-messages",
            "1",
            "--min-signal",
            "-1.0",
            "--no-pass2",
            "--yes",
        ]
    )
    assert rc == 1
    stderr = capsys.readouterr().err
    assert "Extraction errors:" in stderr
    assert "HTTP 400 from openrouter:" in stderr
    assert "max_num_tokens (32768)" in stderr
    assert "(x2)" in stderr
    assert fake_secret not in stderr


def test_render_conversation_and_inspect_include_attachment_extracted_text():
    from liberate.extractors.extract import render_conversation
    from liberate.inspect_cmd import estimate_llm_costs
    from liberate.parsers.base import AttachmentRef

    pasted_body = "PostgreSQL partitioning runbook: " + ("detail line for sizing " * 2500)
    conv_with_att = NormalizedConversation(
        id="c-att-1",
        source="claude",
        title="Runbook Review",
        created_at="2026-01-02T00:00:00Z",
        updated_at="2026-01-02T00:10:00Z",
        messages=[
            NormalizedMessage(role="user", content="Please review the attached runbook."),
            NormalizedMessage(role="assistant", content="Reviewed the partitioning strategy."),
        ],
        attachments=[
            AttachmentRef(
                filename="runbook.txt", file_type="text/plain", extracted_text=pasted_body
            ),
            AttachmentRef(filename="", file_type="text/plain", extracted_text="Unnamed snippet."),
            AttachmentRef(filename="diagram.png", file_type="image/png", extracted_text=None),
        ],
    )
    conv_without_att = NormalizedConversation(
        id="c-att-1",
        source="claude",
        title="Runbook Review",
        created_at="2026-01-02T00:00:00Z",
        updated_at="2026-01-02T00:10:00Z",
        messages=list(conv_with_att.messages),
        attachments=[],
    )

    rendered = render_conversation(conv_with_att)
    assert "[ATTACHMENT runbook.txt]\nPostgreSQL partitioning runbook:" in rendered
    assert "[ATTACHMENT attachment]\nUnnamed snippet." in rendered
    assert "diagram.png" not in rendered

    est_with = estimate_llm_costs([conv_with_att], include_pass2=False)
    est_without = estimate_llm_costs([conv_without_att], include_pass2=False)
    assert est_with["estimated_pass1_calls"] >= 2  # > 48k chars splits into multiple chunks
    assert est_with["estimated_input_tokens"] > est_without["estimated_input_tokens"] + 10_000


def test_http_error_detail_strips_ansi_and_control_characters(monkeypatch):
    from liberate.extractors.llm import OpenRouterProvider

    malicious_msg = (
        "\x1b[31mFatal\x1b[0m \x1b]0;spoofed-title\x07\x9b2Jbad\x00input\x07\x08\x7f\x80\x85value"
    )

    def fake_post(url, **kw):
        return httpx.Response(
            400,
            json={"error": {"message": malicious_msg}},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    with pytest.raises(RuntimeError) as exc_info:
        OpenRouterProvider(api_key="dummy").extract("sys", "hi")
    err_str = str(exc_info.value)
    assert "HTTP 400 from openrouter:" in err_str
    assert "Fatal" in err_str
    assert "badinput value" in err_str
    assert "spoofed-title" not in err_str
    assert not any(ord(ch) <= 0x1F or 0x7F <= ord(ch) <= 0x9F for ch in err_str)


def test_chunks_mixed_english_and_cjk_single_long_line_bounds_every_chunk():
    from liberate.extractors.budget import estimate_tokens
    from liberate.extractors.extract import _chunks
    from liberate.extractors.llm import DEFAULT_CLOUD_CHUNK_CHARS

    mixed_line = ("a" * 150_000) + ("中" * 60_000)
    limit = DEFAULT_CLOUD_CHUNK_CHARS
    body_limit = limit - 112
    token_limit = limit // 3

    t0 = time.monotonic()
    chunks = _chunks(mixed_line, limit)
    elapsed = time.monotonic() - t0

    assert elapsed < 2.0, f"_chunks took too long on 210k mixed line: {elapsed:.3f}s"
    assert len(chunks) >= 9
    for ch in chunks:
        assert len(ch) <= limit
        body = ch.split("\n\n", 1)[1] if "\n\n" in ch else ch
        assert len(body) <= body_limit
        assert estimate_tokens(ch) <= token_limit
    # Both ASCII prefix and CJK suffix are preserved
    assert "a" * 1000 in chunks[0]
    assert "中" * 1000 in chunks[-1]


def test_cjk_extraction_keeps_chinese_and_japanese_facts_and_warns_when_all_filtered(
    tmp_path, monkeypatch, capsys
):
    from liberate.extractors import llm as llm_mod

    zh_fact = "我们决定在新项目中使用蓝色数据库"  # 16 Han chars
    assert len(zh_fact) == 16
    ja_fact = (
        "新しいプロジェクトのデータベースには拡張性と運用コストの観点から"
        "ブルーデータベースを採用することに決定しました"
    )
    assert len(ja_fact) == 55
    ko_fact = "사용자는 베를린에 살며 매일 아침 커피를 즐겨 마십니다"
    ko_short_frag = "네 알겠습니다"

    class _MixedFactProvider(llm_mod.LLMProvider):
        name = "openai"
        default_model = "gpt-4o-mini"

        def validate_credentials(self) -> None:
            return None

        def extract(self, system_prompt: str, content: str) -> str:
            return json.dumps(
                {
                    "decisions": [
                        {"content": zh_fact, "importance": 0.8, "confidence": 0.9},
                        {"content": ja_fact, "importance": 0.8, "confidence": 0.9},
                    ],
                    "facts": [
                        {"content": ko_fact, "importance": 0.8, "confidence": 0.9},
                        {"content": "Blue", "importance": 0.8, "confidence": 0.9},
                        {"content": "蓝色", "importance": 0.8, "confidence": 0.9},
                        {"content": ko_short_frag, "importance": 0.8, "confidence": 0.9},
                    ],
                    "entities": [],
                    "relationships": [],
                }
            )

    conv = NormalizedConversation(
        id="c-cjk-facts",
        source="claude",
        title="CJK Facts",
        created_at="2026-01-06T00:00:00Z",
        updated_at="2026-01-06T00:05:00Z",
        messages=[
            NormalizedMessage(role="user", content="请总结架构决策。"),
            NormalizedMessage(role="assistant", content="我们决定在新项目中使用蓝色数据库。"),
        ],
    )
    res = extract_conversation(conv, _MixedFactProvider())
    kept_contents = [it.content for it in res.items]
    assert zh_fact in kept_contents
    assert ja_fact in kept_contents
    assert ko_fact in kept_contents
    assert "Blue" not in kept_contents
    assert "蓝色" not in kept_contents
    assert ko_short_frag not in kept_contents
    assert res.filtered_items_count == 3

    # When ALL returned candidate items are filtered out, CLI prints a warning with filtered count
    class _OnlyFragmentsProvider(llm_mod.LLMProvider):
        name = "openai"
        default_model = "gpt-4o-mini"

        def validate_credentials(self) -> None:
            return None

        def extract(self, system_prompt: str, content: str) -> str:
            return json.dumps(
                {
                    "facts": [
                        {"content": "Blue", "importance": 0.8, "confidence": 0.9},
                        {"content": "蓝色", "importance": 0.8, "confidence": 0.9},
                    ],
                    "entities": [],
                    "relationships": [],
                }
            )

    src = tmp_path / "src_all_filtered"
    src.mkdir()
    (src / "conversations.json").write_text(
        json.dumps(
            [
                {
                    "uuid": "c-frag-only",
                    "name": "Fragments Only",
                    "created_at": "2026-01-06T00:00:00Z",
                    "updated_at": "2026-01-06T00:05:00Z",
                    "chat_messages": [
                        {
                            "uuid": "m1",
                            "sender": "human",
                            "text": "我们决定在新项目中使用蓝色数据库。" * 15,
                            "created_at": "2026-01-06T00:00:00Z",
                        },
                        {
                            "uuid": "m2",
                            "sender": "assistant",
                            "text": "收到，蓝色数据库已记录。" * 15,
                            "created_at": "2026-01-06T00:01:00Z",
                        },
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(llm_mod, "get_provider", lambda *_a, **_k: _OnlyFragmentsProvider())
    out_dir = tmp_path / "out_all_filtered"
    assert (
        main(
            [
                "extract",
                str(src),
                "-o",
                str(out_dir),
                "--llm-provider",
                "openai",
                "--no-pass2",
                "--yes",
            ]
        )
        == 0
    )
    stderr = capsys.readouterr().err
    assert "Warning: LLM returned 2 candidate item(s)" in stderr
    assert "all 2 were filtered out" in stderr
