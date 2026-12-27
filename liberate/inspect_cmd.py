"""Offline ``inspect`` command: instant export summary, top threads, and LLM cost estimates.

Zero LLM calls, zero third-party dependencies beyond core PyYAML.
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any

from .extractors.budget import (
    HEADLINE_MODEL_PRICING,
    PRICING_AS_OF,
    estimate_tokens,
    prompt_template_tokens,
)
from .extractors.extract import _chunks, render_conversation
from .extractors.llm import DEFAULT_CLOUD_CHUNK_CHARS
from .extractors.triage import triage
from .parsers.base import NormalizedConversation, apply_conflicting_dnr_exclusions
from .parsers.registry import detect_and_parse

_MODEL_PRICING = HEADLINE_MODEL_PRICING


def filter_conversations(
    conversations: list[NormalizedConversation],
    *,
    skip_native_memory: bool = False,
    skip_projects: bool = False,
    include_shared: bool = False,
    since: str | None = None,
) -> list[NormalizedConversation]:
    """Apply source-level skip and date filters while preserving Tier-0 items."""
    out = list(conversations)
    if skip_native_memory:
        out = [c for c in out if c.kind != "native_memory"]
    if skip_projects:
        out = [c for c in out if c.kind not in ("project", "project_doc")]
    if not include_shared:
        out = [c for c in out if not c.metadata.get("shared")]
    if since:
        cutoff = since.strip()[:10]
        filtered: list[NormalizedConversation] = []
        for c in out:
            if c.kind != "conversation":
                filtered.append(c)
                continue
            stamp = (c.updated_at or c.created_at or "")[:10]
            if not stamp or stamp >= cutoff:
                filtered.append(c)
        out = filtered
    return out


def select_top_kept(
    kept: list[tuple[NormalizedConversation, float]],
    top: int | None,
) -> list[tuple[NormalizedConversation, float]]:
    """Keep all Tier-0 non-conversation items plus the top *N* highest-signal conversations.

    Ranks strictly by the raw signal score (higher is better — never promotes 0.0 to 0.5
    ahead of 0.3!).
    """
    if top is None or top <= 0:
        return kept
    tier0 = [(c, s) for c, s in kept if c.kind != "conversation"]
    convs = [(c, s) for c, s in kept if c.kind == "conversation"]
    convs.sort(
        key=lambda pair: (
            -pair[1],
            -pair[0].message_count,
            -(pair[0].user_word_count + pair[0].assistant_word_count),
            pair[0].title.lower(),
        )
    )
    return tier0 + convs[:top]


def default_note_importance(raw_score: float) -> float:
    """Map raw triage signal score monotonically into ``[0.2, 1.0]`` vault note importance."""
    return round(min(1.0, max(0.2, 0.5 + float(raw_score))), 3)


def estimate_llm_costs(
    conversations: list[NormalizedConversation],
    *,
    include_pass2: bool = True,
    chunk_chars: int = DEFAULT_CLOUD_CHUNK_CHARS,
) -> dict[str, Any]:
    """Estimate Pass 1 + Pass 2 calls, CJK-aware tokens, and low–high USD cost range."""
    extract_prompt_toks = prompt_template_tokens("extract_v1")
    link_prompt_toks = prompt_template_tokens("link_v1")

    total_chars = 0
    pass1_calls = 0
    pass1_input_tokens = 0
    for c in conversations:
        rendered = render_conversation(c)
        total_chars += len(rendered)
        chunks = _chunks(rendered, chunk_chars)
        pass1_calls += len(chunks)
        for ch in chunks:
            pass1_input_tokens += estimate_tokens(ch) + extract_prompt_toks

    pass1_out_low = max(pass1_calls * 250, int(pass1_input_tokens * 0.10)) if pass1_calls else 0
    pass1_out_high = max(pass1_calls * 900, int(pass1_input_tokens * 0.28)) if pass1_calls else 0

    if include_pass2 and len(conversations) >= 2:
        pass2_calls_low = max(1, len(conversations) // 6)
        pass2_calls_high = max(1, math.ceil(len(conversations) / 3))
        pass2_calls = max(1, round((pass2_calls_low + pass2_calls_high) / 2))
        pass2_in_low = pass2_calls_low * (link_prompt_toks + 1200)
        pass2_in_high = pass2_calls_high * (link_prompt_toks + 2800)
        pass2_out_low = pass2_calls_low * 250
        pass2_out_high = pass2_calls_high * 750
    else:
        pass2_calls_low = pass2_calls_high = pass2_calls = 0
        pass2_in_low = pass2_in_high = 0
        pass2_out_low = pass2_out_high = 0

    in_low = pass1_input_tokens + pass2_in_low
    in_high = pass1_input_tokens + pass2_in_high
    input_tokens = (in_low + in_high) // 2
    out_low = pass1_out_low + pass2_out_low
    out_high = pass1_out_high + pass2_out_high
    output_tokens = (out_low + out_high) // 2

    models = []
    for provider, model, in_rate, out_rate in HEADLINE_MODEL_PRICING:
        cost_low = (in_low / 1_000_000.0) * in_rate + (out_low / 1_000_000.0) * out_rate
        cost_high = (in_high / 1_000_000.0) * in_rate + (out_high / 1_000_000.0) * out_rate
        cost_mid = (cost_low + cost_high) / 2.0
        models.append(
            {
                "provider": provider,
                "model": model,
                "is_local_free": in_rate == 0.0 and out_rate == 0.0,
                "estimated_usd": round(cost_mid, 6),
                "estimated_usd_low": round(cost_low, 6),
                "estimated_usd_high": round(cost_high, 6),
                "pricing_as_of": PRICING_AS_OF,
            }
        )
    return {
        "conversations": len(conversations),
        "input_chars": total_chars,
        "pricing_as_of": PRICING_AS_OF,
        "prompt_tokens_extract": extract_prompt_toks,
        "prompt_tokens_link": link_prompt_toks,
        "estimated_pass1_calls": pass1_calls,
        "estimated_pass2_calls": pass2_calls,
        "estimated_pass2_calls_low": pass2_calls_low,
        "estimated_pass2_calls_high": pass2_calls_high,
        "estimated_total_calls": pass1_calls + pass2_calls,
        "estimated_input_tokens": input_tokens,
        "estimated_input_tokens_low": in_low,
        "estimated_input_tokens_high": in_high,
        "estimated_output_tokens": output_tokens,
        "estimated_output_tokens_low": out_low,
        "estimated_output_tokens_high": out_high,
        "models": models,
    }


def inspect_export(
    path: Path,
    source: str | None = None,
    *,
    min_signal: float | None = None,
    min_messages: int | None = None,
    include_shared: bool = False,
    include_thinking: bool = False,
    include_group_chats: bool = False,
    include_branches: bool = False,
    skip_native_memory: bool = False,
    skip_projects: bool = False,
    since: str | None = None,
    top: int | None = None,
) -> dict[str, Any]:
    """Parse and triage an export offline, returning a structured summary dict."""
    raw = detect_and_parse(
        path,
        source,
        include_thinking=include_thinking,
        include_shared=include_shared,
        include_branches=include_branches,
    )
    apply_conflicting_dnr_exclusions(raw)
    detected_source = source or (raw[0].source if raw else "unknown")
    excluded_shared = 0 if include_shared else sum(1 for c in raw if c.metadata.get("shared"))
    filtered = filter_conversations(
        raw,
        skip_native_memory=skip_native_memory,
        skip_projects=skip_projects,
        include_shared=include_shared,
        since=since,
    )
    excluded_dnr = sum(1 for c in filtered if c.do_not_remember)

    # Local archive retention (all non-DNR/non-shared unless explicit thresholds passed)
    arch_min_sig = -1e9 if min_signal is None else min_signal
    arch_min_msg = 0 if min_messages is None else min_messages
    arch_res = triage(
        filtered,
        min_signal=arch_min_sig,
        min_messages=arch_min_msg,
    )
    archived = select_top_kept([(r.conversation, r.score) for r in arch_res if r.keep], top)
    archived_convs = [(c, s) for c, s in archived if c.kind == "conversation"]
    archived_tier0 = sum(1 for c, _ in archived if c.kind != "conversation")

    # LLM distillation triage (excludes group chats by default unless opted in)
    distill_pool = [
        c
        for c in filtered
        if include_group_chats or not (c.is_group_chat or c.metadata.get("group_chat"))
    ]
    eff_min_signal = 0.0 if min_signal is None else min_signal
    eff_min_messages = 2 if min_messages is None else min_messages
    t_res = triage(
        distill_pool,
        min_signal=eff_min_signal,
        min_messages=eff_min_messages,
    )
    # Keep RAW triage scores for accurate `--top` ranking!
    kept = [(r.conversation, r.score) for r in t_res if r.keep]
    kept = select_top_kept(kept, top)

    by_kind: Counter[str] = Counter()
    for c in filtered:
        if c.kind == "conversation" and c.metadata.get("design_chat"):
            by_kind["design_chat"] += 1
        elif c.kind == "conversation" and c.is_group_chat:
            by_kind["group_chat"] += 1
        else:
            by_kind[c.kind] += 1

    dates = sorted(c.created_at[:10] for c in filtered if c.created_at and len(c.created_at) >= 10)
    kept_convs = [(c, s) for c, s in kept if c.kind == "conversation"]
    ranked_pool = kept_convs or archived_convs
    ranked_top = sorted(
        ranked_pool,
        key=lambda pair: (-pair[1], -pair[0].message_count, pair[0].title.lower()),
    )[:10]

    top_threads = [
        {
            "id": c.id,
            "title": c.title,
            "created": c.created_at[:10] if c.created_at else "",
            "messages": c.message_count,
            "words": c.user_word_count + c.assistant_word_count,
            "signal": round(score, 3),
            "artifacts": len(c.artifacts),
        }
        for c, score in ranked_top
    ]

    return {
        "path": str(path),
        "source": detected_source,
        "parsed_items": len(raw),
        "total_items": len(filtered),
        "by_kind": dict(sorted(by_kind.items())),
        "artifacts_count": sum(len(c.artifacts) for c in filtered),
        "attachments_count": sum(len(c.attachments) for c in filtered),
        "omitted_branch_endpoints": sum(c.omitted_branch_endpoints for c in filtered),
        "omitted_branch_messages": sum(c.omitted_branch_messages for c in filtered),
        "do_not_remember_count": sum(1 for c in filtered if c.do_not_remember),
        "excluded_dnr": excluded_dnr,
        "excluded_shared": excluded_shared,
        "archived_total": len(archived),
        "archived_conversations": len(archived_convs),
        "archived_tier0": archived_tier0,
        "kept_total": len(kept),
        "kept_conversations": len(kept_convs),
        "distill_conversations": len(kept_convs),
        "kept_tier0": sum(1 for c, _ in kept if c.kind != "conversation"),
        "skipped_by_triage": sum(1 for r in t_res if not r.keep),
        "date_range": {"earliest": dates[0], "latest": dates[-1]} if dates else None,
        "top_threads": top_threads,
        "llm_estimate": estimate_llm_costs([c for c, _ in kept_convs]),
    }


def format_inspect_report(summary: dict[str, Any]) -> str:
    """Format an ``inspect_export`` summary dict for crisp terminal output."""
    lines = [
        f"Export inspection: {summary['path']}",
        f"  Source:          {summary['source']}",
        f"  Total items:     {summary['total_items']} ({summary['by_kind']})",
        f"  Local archive:   {summary.get('archived_total', summary['kept_total'])} "
        f"({summary.get('archived_conversations', summary['kept_conversations'])} conversations, "
        f"{summary.get('archived_tier0', summary['kept_tier0'])} native context items; "
        f"excluded {summary.get('excluded_dnr', 0)} DNR, "
        f"{summary.get('excluded_shared', 0)} shared)",
        f"  For LLM/Skill:   {summary.get('distill_conversations', summary['kept_conversations'])} "
        f"conversations selected by signal triage ({summary['skipped_by_triage']} skipped)",
        f"  Artifacts:       {summary['artifacts_count']} | "
        f"Attachments: {summary['attachments_count']} | "
        f"Do-not-remember: {summary['do_not_remember_count']}",
    ]
    om_ep = summary.get("omitted_branch_endpoints", 0)
    om_msg = summary.get("omitted_branch_messages", 0)
    if om_ep or om_msg:
        lines.append(
            f"  Alt branches:    {om_ep} omitted branch endpoint(s) ({om_msg} message(s); "
            "use --include-branches to append)"
        )
    dr = summary.get("date_range")
    if dr:
        lines.append(f"  Date range:      {dr['earliest']} .. {dr['latest']}")

    threads = summary.get("top_threads") or []
    if threads:
        lines += ["", "Top signal threads:"]
        for i, t in enumerate(threads, 1):
            date = t["created"] or "unknown"
            art_s = f", {t['artifacts']} artifacts" if t["artifacts"] else ""
            lines.append(
                f"  {i:>2}. [{t['signal']:.2f}] {t['title'][:62]} "
                f"({date}, {t['messages']} msgs, {t['words']} words{art_s})"
            )

    est = summary.get("llm_estimate") or {}
    p1_calls = est.get("estimated_pass1_calls", est.get("conversations", 0))
    p2_calls = est.get("estimated_pass2_calls", 0)
    p_as_of = est.get("pricing_as_of", PRICING_AS_OF)
    lines += [
        "",
        f"Estimated LLM distillation ({est.get('conversations', 0)} conversations, "
        f"~{p1_calls} Pass-1 + ~{p2_calls} Pass-2 calls, "
        f"~{est.get('estimated_input_tokens', 0):,} in / "
        f"~{est.get('estimated_output_tokens', 0):,} out tokens; "
        f"prices as of {p_as_of}, estimate only — not a billing guarantee):",
    ]
    for m in est.get("models") or []:
        if m.get("is_local_free"):
            cost_str = "free (local)"
        else:
            lo = float(m.get("estimated_usd_low", m.get("estimated_usd", 0.0)))
            hi = float(m.get("estimated_usd_high", m.get("estimated_usd", 0.0)))
            lo_s = "<$0.01" if lo < 0.01 else f"${lo:.2f}"
            hi_s = "<$0.01" if hi < 0.01 else f"${hi:.2f}"
            cost_str = lo_s if lo_s == hi_s else f"{lo_s}–{hi_s}"
        lines.append(f"  - {m['provider']:<10} {m['model']:<24} {cost_str}")

    return "\n".join(lines)
