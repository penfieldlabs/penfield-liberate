"""Deterministic triage scoring (see docs/ARCHITECTURE.md, Pipeline).

Scores each conversation on likely knowledge value. Deterministic by default; an LLM
triage pass is a future opt-in. Non-conversation items (custom instructions, native
memory, projects) bypass scoring and are always kept — they are high-signal by nature.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..parsers.base import NormalizedConversation
from ..util import count_words

_DECISION_KW = (
    "we decided",
    "going with",
    "final approach",
    "let's go with",
    "decided to",
    "i'll go with",
    "we'll use",
)
_CORRECTION_KW = (
    "actually,",
    "i was wrong",
    "correction",
    "that's wrong",
    "not what i meant",
    "my mistake",
    "to correct",
)


@dataclass
class TriageResult:
    conversation: NormalizedConversation
    score: float
    keep: bool
    reason: str  # why kept or skipped


def score_conversation(conv: NormalizedConversation) -> float:
    """Deterministic signal score. Base 0.0."""
    score = 0.0
    turns = conv.message_count
    words = conv.user_word_count + conv.assistant_word_count

    if turns > 10:
        score += 0.2
    blob = _searchable_text(conv)
    if any(kw in blob for kw in _DECISION_KW):
        score += 0.3
    if any(kw in blob for kw in _CORRECTION_KW):
        score += 0.2
    fb = conv.metadata.get("feedback") or {}
    if fb.get("thumbs_up"):
        score += 0.3
    if fb.get("thumbs_down"):
        score -= 0.2
    att_words = sum(
        count_words(att.extracted_text) for att in conv.attachments if att.extracted_text
    )
    if turns < 3 and (words + att_words) < 100:
        score -= 0.5
    if conv.artifacts:
        score += 0.1
    if conv.metadata.get("has_reasoning"):
        score += 0.1
    return round(score, 3)


def _searchable_text(conv: NormalizedConversation, cap: int = 200_000) -> str:
    parts, total = [], 0
    for m in conv.messages:
        parts.append(m.content.lower())
        total += len(m.content)
        if total >= cap:
            break
    return "\n".join(parts)


def triage(
    conversations: list[NormalizedConversation],
    *,
    min_signal: float = 0.0,
    min_messages: int = 2,
) -> list[TriageResult]:
    results: list[TriageResult] = []
    for conv in conversations:
        if conv.do_not_remember:
            results.append(TriageResult(conv, 0.0, False, "skipped: do_not_remember (ADR-0012)"))
            continue
        # special, non-conversation items are always kept (unless marked do_not_remember)
        if conv.kind != "conversation":
            results.append(TriageResult(conv, 1.0, True, f"kept: {conv.kind}"))
            continue
        if conv.message_count < min_messages:
            results.append(
                TriageResult(
                    conv, 0.0, False, f"skipped: under min_messages ({conv.message_count})"
                )
            )
            continue
        score = score_conversation(conv)
        conv.metadata["signal"] = score
        if score < min_signal:
            results.append(TriageResult(conv, score, False, f"skipped: below min_signal ({score})"))
        else:
            results.append(TriageResult(conv, score, True, f"kept: signal {score}"))
    return results
