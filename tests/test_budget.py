"""Tests for cost estimation, budget caps, parallel settlement, and retry billing."""

from __future__ import annotations

import json
import threading
import time
from unittest import mock

import httpx
import pytest

from liberate.cli import main
from liberate.extractors.budget import (
    PRICING_AS_OF,
    BudgetExceededError,
    BudgetTracker,
    estimate_tokens,
    prompt_template_tokens,
)
from liberate.extractors.extract import extract_conversations
from liberate.extractors.llm import OpenAIProvider, OpenRouterProvider
from liberate.inspect_cmd import estimate_llm_costs
from liberate.parsers.base import NormalizedConversation, NormalizedMessage


def _cg_msg(
    nid: str,
    parent: str | None,
    role: str,
    text: str,
    *,
    ts: float = 1700000000.0,
    ct: str = "text",
    children: list[str] | None = None,
    extra_meta: dict | None = None,
    recipient: str | None = None,
) -> tuple[str, dict]:
    msg: dict = {
        "id": nid,
        "author": {"role": role},
        "create_time": ts,
        "content": {"content_type": ct, "parts": [text]} if ct == "text" else {"content_type": ct},
        "metadata": dict(extra_meta or {}),
    }
    if recipient is not None:
        msg["recipient"] = recipient
    return nid, {"id": nid, "parent": parent, "children": list(children or []), "message": msg}


def _cg_conv_raw(
    cid: str,
    title: str,
    nodes: dict[str, dict],
    current_node: str,
    *,
    extra: dict | None = None,
) -> dict:
    obj: dict = {
        "id": cid,
        "title": title,
        "create_time": 1700000000.0,
        "update_time": 1700000500.0,
        "current_node": current_node,
        "mapping": nodes,
    }
    if extra:
        obj.update(extra)
    return obj


def _rich_cg_conv(cid: str, title: str, topic: str) -> dict:
    root = {"id": "root", "parent": None, "children": ["u1"], "message": None}
    n1 = _cg_msg(
        "u1",
        "root",
        "user",
        f"We decided to standardize {topic} architecture with strict durability guarantees. " * 4,
        ts=1700000001.0,
        children=["a1"],
    )
    n2 = _cg_msg(
        "a1",
        "u1",
        "assistant",
        f"Standardizing {topic} with transactional storage and automated failover is sound. " * 4,
        ts=1700000002.0,
        children=["u2"],
    )
    n3 = _cg_msg(
        "u2",
        "a1",
        "user",
        f"Let's finalize the {topic} rollout plan and document the operational constraints.",
        ts=1700000003.0,
        children=["a2"],
    )
    n4 = _cg_msg(
        "a2",
        "u2",
        "assistant",
        f"Finalized {topic} rollout plan with zero-downtime migration steps and monitoring.",
        ts=1700000004.0,
    )
    mapping = {"root": root, n1[0]: n1[1], n2[0]: n2[1], n3[0]: n3[1], n4[0]: n4[1]}
    return _cg_conv_raw(cid, title, mapping, "a2")


def test_cost_estimation_cjk_prompt_size_pass2_and_pricing_date():
    en_conv = NormalizedConversation(
        id="en1",
        source="chatgpt",
        title="English Chat",
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T00:00:00Z",
        messages=[NormalizedMessage(role="user", content="Hello world " * 80)],
        message_count=1,
    )
    ja_conv = NormalizedConversation(
        id="ja1",
        source="chatgpt",
        title="日本語チャット",
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T00:00:00Z",
        messages=[
            NormalizedMessage(
                role="user", content="データベース設計の意思決定について相談します。" * 40
            )
        ],
        message_count=1,
    )
    # Prompt template is measured dynamically (~1,500-2,000 tokens, NOT hardcoded 450)
    assert prompt_template_tokens("extract_v1") >= 1200
    # CJK estimate is significantly higher than naive chars // 4
    ja_text = ja_conv.messages[0].content
    assert estimate_tokens(ja_text) > len(ja_text)  # ~1.5 tokens/char for CJK

    est = estimate_llm_costs([en_conv, ja_conv], include_pass2=True)
    assert est["pricing_as_of"] == PRICING_AS_OF
    assert est["estimated_pass1_calls"] == 2
    assert est["estimated_pass2_calls"] >= 1
    assert est["estimated_total_calls"] >= 3
    for m in est["models"]:
        assert "estimated_usd_low" in m and "estimated_usd_high" in m
        assert m["estimated_usd_low"] <= m["estimated_usd_high"]


def test_budget_caps_resume_from_cache_and_refuse_unknown_or_claude_cli(
    tmp_path, monkeypatch, capsys
):
    src = tmp_path / "cap_src"
    src.mkdir()
    convs = [
        _rich_cg_conv("c1", "Topic Alpha", "PostgreSQL"),
        _rich_cg_conv("c2", "Topic Beta", "PostgreSQL"),
        _rich_cg_conv("c3", "Topic Gamma", "Redis"),
        _rich_cg_conv("c4", "Topic Delta", "Kafka"),
    ]
    (src / "conversations-000.json").write_text(json.dumps(convs), encoding="utf-8")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-" + "dummy-key-value-1234")

    # 1. Unknown model pricing MUST refuse --max-cost (never treated as $0)
    with pytest.raises(SystemExit) as exc_unk:
        main(
            [
                "extract",
                str(src),
                "-o",
                str(tmp_path / "out_unk"),
                "--llm-provider",
                "openai",
                "--llm-model",
                "totally-unknown-model-xyz",
                "--max-cost",
                "0.50",
                "--yes",
            ]
        )
    assert "unknown" in str(exc_unk.value).lower()
    assert "--max-calls" in str(exc_unk.value)

    # 2. claude-cli MUST refuse --max-cost
    with pytest.raises(SystemExit) as exc_cli:
        main(
            [
                "extract",
                str(src),
                "-o",
                str(tmp_path / "out_cli"),
                "--llm-provider",
                "claude-cli",
                "--max-cost",
                "1.00",
                "--yes",
            ]
        )
    assert "claude-cli" in str(exc_cli.value).lower()
    assert "--max-calls" in str(exc_cli.value)

    # 3. --max-calls cap hit -> stop cleanly, preserve cache, no bundle -> raise cap -> resume!
    calls_seen: list[str] = []

    class _FakeResp:
        status_code = 200
        headers: dict[str, str] = {}
        text = ""

        def __init__(self, payload: dict) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return self._payload

    def _fake_post(url, *, headers=None, json=None, timeout=None):  # noqa: A002
        user_msg = json["messages"][1]["content"]
        calls_seen.append(user_msg[:40])
        if user_msg.startswith("GROUP:"):
            content_obj = {"relationships": []}
        else:
            title_line = user_msg.splitlines()[0]
            content_obj = {
                "skip_reason": None,
                "decisions": [
                    {
                        "title": f"Decision for {title_line}",
                        "content": (
                            f"Decided durability architecture based on {title_line} with full "
                            "operational constraints and failover verification."
                        ),
                        "importance": 0.85,
                        "confidence": 0.9,
                        "tags": ["architecture", "storage"],
                    }
                ],
                "entities": [
                    {"name": "PostgreSQL", "type": "tool", "facts": ["Primary ACID store"]}
                ],
                "relationships": [],
            }
        import json as _j

        return _FakeResp(
            {
                "choices": [{"message": {"content": _j.dumps(content_obj)}}],
                "usage": {"prompt_tokens": 500, "completion_tokens": 120},
            }
        )

    out_calls = tmp_path / "out_calls"
    with mock.patch("httpx.post", side_effect=_fake_post):
        rc1 = main(
            [
                "extract",
                str(src),
                "-o",
                str(out_calls),
                "--llm-provider",
                "openai",
                "--llm-model",
                "gpt-4o-mini",
                "--concurrency",
                "1",
                "--max-calls",
                "2",
                "--bundle",
                "--yes",
            ]
        )
    assert rc1 == 1
    assert len(calls_seen) == 2
    assert not (out_calls / "penfield-bundle.zip").exists()
    err_cap = capsys.readouterr().err
    assert "Budget cap reached" in err_cap

    # Re-run exact same command with higher --max-calls -> resumes cleanly, hits cache for first 2!
    with mock.patch("httpx.post", side_effect=_fake_post):
        rc2 = main(
            [
                "extract",
                str(src),
                "-o",
                str(out_calls),
                "--llm-provider",
                "openai",
                "--llm-model",
                "gpt-4o-mini",
                "--concurrency",
                "1",
                "--max-calls",
                "10",
                "--bundle",
                "--yes",
            ]
        )
    assert rc2 == 0
    # 2 initial Pass-1 + 2 remaining Pass-1 + >=1 Pass-2 (first 2 NOT repeated!)
    assert len(calls_seen) <= 6
    assert (out_calls / "penfield-bundle.zip").is_file()

    # 4. --max-cost cap hit -> raise --max-cost -> resumes from cache without repeating paid calls!
    calls_cost: list[str] = []

    def _fake_post_cost(url, *, headers=None, json=None, timeout=None):  # noqa: A002
        calls_cost.append(json["messages"][1]["content"][:30])
        return _fake_post(url, headers=headers, json=json, timeout=timeout)

    out_cost = tmp_path / "out_cost"
    # gpt-4o: input $2.50/1M, output $10.00/1M -> worst-case 4096 output = ~$0.041 per call.
    # A cap of $0.05 allows 1 request (settled at ~$0.00245), then 2nd fits too; use $0.042 so
    # 1st call runs (worst-case ~$0.045 exceeds $0.042? Wait: compute exact reserve).
    # For gpt-4o-mini ($0.15 in, $0.60 out): 4096 out = $0.0024576 + ~2000 in ($0.0003) = ~$0.00276.
    # Settled: 500 in ($0.000075) + 120 out ($0.000072) = $0.000147.
    # With gpt-4o ($2.50 in, $10/1M out): worst-case ~2000 in + 4096 out (~$0.046).
    # Settled with 500 in + 120 out = $0.00245.
    # Set max_cost = $0.048: 1st request reserves ~$0.046 (fits!), settles to $0.00245.
    # 2nd request needs $0.00245 + $0.046 = $0.04845 > $0.048 -> STOPS after exactly 1 call!
    with mock.patch("httpx.post", side_effect=_fake_post_cost):
        rc_c1 = main(
            [
                "extract",
                str(src),
                "-o",
                str(out_cost),
                "--llm-provider",
                "openai",
                "--llm-model",
                "gpt-4o",
                "--concurrency",
                "1",
                "--max-cost",
                "0.048",
                "--no-pass2",
                "--yes",
            ]
        )
    assert rc_c1 == 1
    assert len(calls_cost) == 1

    with mock.patch("httpx.post", side_effect=_fake_post_cost):
        rc_c2 = main(
            [
                "extract",
                str(src),
                "-o",
                str(out_cost),
                "--llm-provider",
                "openai",
                "--llm-model",
                "gpt-4o",
                "--concurrency",
                "1",
                "--max-cost",
                "1.00",
                "--no-pass2",
                "--yes",
            ]
        )
    assert rc_c2 == 0
    # 1 from first run + 3 remaining from second run = exactly 4 total (no duplicate paid call!)
    assert len(calls_cost) == 4


def test_parallel_workers_with_retries_never_overshoot_caps(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-" + "parallel-key-5678")
    provider = OpenAIProvider(model="gpt-4o-mini")
    provider.budget = BudgetTracker(max_calls=3)

    sent_lock = threading.Lock()
    sent_count = [0]

    class _Resp429:
        status_code = 429
        headers = {"retry-after": "0"}
        text = "rate limited"

    class _RespOK:
        status_code = 200
        headers: dict[str, str] = {}
        text = ""

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "choices": [{"message": {"content": '{"skip_reason": "none"}'}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            }

    def _flaky_post(url, *, headers=None, json=None, timeout=None):  # noqa: A002
        with sent_lock:
            sent_count[0] += 1
            n = sent_count[0]
        time.sleep(0.02)
        return _Resp429() if n <= 2 else _RespOK()

    from liberate.extractors.extract import extract_conversations

    convs = [
        NormalizedConversation(
            id=f"p{i}",
            source="chatgpt",
            title=f"Parallel {i}",
            created_at="2026-01-01T00:00:00Z",
            updated_at="2026-01-01T00:00:00Z",
            messages=[NormalizedMessage(role="user", content=f"Content {i}")],
            message_count=1,
        )
        for i in range(6)
    ]

    with (
        mock.patch("httpx.post", side_effect=_flaky_post),
        mock.patch("liberate.extractors.llm.time.sleep", return_value=None),
    ):
        results = extract_conversations(convs, provider, "prompt", concurrency=4)

    # Every retry counted; total HTTP requests sent MUST be <= 3!
    assert sent_count[0] <= 3
    assert provider.budget.calls_made <= 3
    assert any(r.budget_exceeded for r in results)

    # Parallel worst-case cost reservation: 4 workers competing for budget that fits ONLY 1
    # worst-case reservation simultaneously MUST NEVER launch 2 concurrent overshooting calls!
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-" + "parallel-key-9999")
    prov2 = OpenRouterProvider(model="anthropic/claude-sonnet-4-5")
    # claude-sonnet-4-5: $3/1M in, $15/1M out -> 4096 out = $0.06144 per reservation.
    # Cap at $0.075 -> at most 1 in-flight worst-case reservation allowed at a time!
    prov2.budget = BudgetTracker(
        max_cost_usd=0.075,
        input_rate_per_1m=3.0,
        output_rate_per_1m=15.0,
    )
    in_flight = [0]
    max_in_flight = [0]

    def _slow_ok_post(url, *, headers=None, json=None, timeout=None):  # noqa: A002
        with sent_lock:
            in_flight[0] += 1
            max_in_flight[0] = max(max_in_flight[0], in_flight[0])
        time.sleep(0.05)
        with sent_lock:
            in_flight[0] -= 1
        return _RespOK()

    with mock.patch("httpx.post", side_effect=_slow_ok_post):
        extract_conversations(convs[:4], prov2, "prompt", concurrency=4)

    assert max_in_flight[0] == 1
    assert prov2.budget.spent_usd <= 0.075


def test_parallel_workers_wait_for_inflight_settlement_before_failing_max_cost(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-" + "cond-wait-9876")
    prov = OpenAIProvider(model="gpt-4o")
    # gpt-4o: $2.50/1M in, $10.00/1M out -> worst-case 4096 out reserve ~$0.0412 per call.
    # Each settled response reports 2000 in ($0.005) + 1000 out ($0.010) = $0.015.
    # Budget = $0.15: at most 3 concurrent reservations fit at once, yet 8 parallel workers
    # waiting on Condition should utilize $0.120 (80% of budget, 8 calls) and NEVER exceed $0.15!
    prov.budget = BudgetTracker(
        max_cost_usd=0.15,
        input_rate_per_1m=2.5,
        output_rate_per_1m=10.0,
    )
    lock = threading.Lock()
    in_flight = [0]
    max_in_flight = [0]
    calls = [0]

    class _RespOK:
        status_code = 200
        headers: dict[str, str] = {}
        text = ""

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "choices": [{"message": {"content": '{"skip_reason": "empty"}'}}],
                "usage": {"prompt_tokens": 2000, "completion_tokens": 1000},
            }

    def _post(url, *, headers=None, json=None, timeout=None):  # noqa: A002
        with lock:
            calls[0] += 1
            in_flight[0] += 1
            max_in_flight[0] = max(max_in_flight[0], in_flight[0])
        time.sleep(0.02)
        with lock:
            in_flight[0] -= 1
        return _RespOK()

    convs = [
        NormalizedConversation(
            id=f"w{i}",
            source="chatgpt",
            title=f"Worker {i}",
            created_at="2026-01-01T00:00:00Z",
            updated_at="2026-01-01T00:00:00Z",
            messages=[NormalizedMessage(role="user", content=f"Message {i}")],
            message_count=1,
        )
        for i in range(12)
    ]

    with mock.patch("httpx.post", side_effect=_post):
        results = extract_conversations(convs, prov, "prompt", concurrency=8)

    # Utilized 80% of budget (8 calls = $0.120 out of $0.15), never exceeded cap or reservation!
    assert calls[0] == 8
    assert max_in_flight[0] <= 3
    assert prov.budget.spent_usd <= 0.15
    assert prov.budget.spent_usd >= 0.11
    assert sum(1 for r in results if not r.budget_exceeded and not r.error) == 8
    assert any(r.budget_exceeded for r in results)


def test_timeout_charges_conservative_worst_case_while_connect_error_and_429_charge_zero(
    monkeypatch,
):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-" + "timeout-cost-5555")

    # 1. ReadTimeout -> charges worst-case input + max_output (NOT $0!)
    prov_to = OpenAIProvider(model="gpt-4o")
    prov_to.budget = BudgetTracker(
        max_calls=1,
        max_cost_usd=1.0,
        input_rate_per_1m=2.5,
        output_rate_per_1m=10.0,
    )
    with (
        mock.patch("httpx.post", side_effect=httpx.ReadTimeout("timed out")),
        mock.patch("liberate.extractors.llm.time.sleep", return_value=None),
    ):
        with pytest.raises(BudgetExceededError):
            prov_to.extract("system prompt", "user content")
    # Worst-case 4096 output at $10/1M = $0.04096 + input > $0.04
    assert prov_to.budget.spent_usd > 0.04

    # 2. ConnectError (refused) -> settles $0
    prov_ce = OpenAIProvider(model="gpt-4o")
    prov_ce.budget = BudgetTracker(
        max_calls=1,
        max_cost_usd=1.0,
        input_rate_per_1m=2.5,
        output_rate_per_1m=10.0,
    )
    with (
        mock.patch("httpx.post", side_effect=httpx.ConnectError("connection refused")),
        mock.patch("liberate.extractors.llm.time.sleep", return_value=None),
    ):
        with pytest.raises(BudgetExceededError):
            prov_ce.extract("system prompt", "user content")
    assert prov_ce.budget.spent_usd == 0.0

    # 3. HTTP 429 -> settles $0
    class _R429:
        status_code = 429
        headers = {"retry-after": "0"}
        text = "rate limit"

    prov_429 = OpenAIProvider(model="gpt-4o")
    prov_429.budget = BudgetTracker(
        max_calls=1,
        max_cost_usd=1.0,
        input_rate_per_1m=2.5,
        output_rate_per_1m=10.0,
    )
    with (
        mock.patch("httpx.post", return_value=_R429()),
        mock.patch("liberate.extractors.llm.time.sleep", return_value=None),
    ):
        with pytest.raises(BudgetExceededError):
            prov_429.extract("system prompt", "user content")
    assert prov_429.budget.spent_usd == 0.0
