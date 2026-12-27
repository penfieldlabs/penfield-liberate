"""LLM extraction pipeline (ADR-0007 richness, ADR-0008 model-response value, ADR-0010 chunking).

Pass 1: Reads a whole conversation and distills durable knowledge into rich, self-contained
memories with per-conversation SHA256 disk caching and provider-aware dynamic chunk sizing.
Pass 2: Groups distilled notes by shared entity/project/tag and discovers cross-conversation
relationships (supersedes, updates, contradicts, evolution_of, supports, depends_on).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..parsers.base import NormalizedConversation, NormalizedMessage
from ..schema import VALID_REL_TYPES, normalize_tags
from ..util import count_words, effective_content_length
from ..vault_io import (
    is_dnr_flagged,
    read_vault,
    strip_alternate_branches_strict,
    strip_relationships_section,
)
from .budget import BudgetExceededError, estimate_token_float, estimate_tokens
from .cache import ExtractCache, compute_cache_key
from .llm import DEFAULT_CLOUD_CHUNK_CHARS, LLMProvider

PROMPT_VERSION = "extract_v1"
LINK_PROMPT_VERSION = "link_v1"
_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
_PROMPT_PATH = _PROMPTS_DIR / f"{PROMPT_VERSION}.md"
_LINK_PROMPT_PATH = _PROMPTS_DIR / f"{LINK_PROMPT_VERSION}.md"

# extraction category -> (Penfield memory_type, richer Obsidian note_type)
_CATEGORY_TYPE: dict[str, tuple[str, str]] = {
    "decisions": ("conversation", "decision"),
    "facts": ("fact", "fact"),
    "insights": ("insight", "insight"),
    "corrections": ("correction", "correction"),
    "preferences": ("fact", "preference"),
    "strategies": ("strategy", "strategy"),
    "tasks": ("task", "task"),
}
_CHUNK_CHARS = DEFAULT_CLOUD_CHUNK_CHARS

_GENERIC_TAGS: frozenset[str] = frozenset(
    {"imported", "claude", "chatgpt", "preference", "reasoning", "has-artifacts", "entity"}
)


_ENTITY_KEY_STRIP_RE = re.compile(r"[^\w+#]+", re.UNICODE)
_NON_PERSON_ALIASES: dict[str, str] = {
    "postgres": "postgresql",
    "postgresql": "postgresql",
    "nodejs": "nodejs",
    "nextjs": "nextjs",
    "typescript": "typescript",
    "javascript": "javascript",
    "k8s": "kubernetes",
    "kubernetes": "kubernetes",
    "py": "python",
}


def canonical_entity_key(name: str, ent_type: str) -> str:
    """Canonical entity resolution key shared by Entity and EntityProfile."""
    stripped = name.strip().lower()
    norm_type = (ent_type or "entity").strip().lower() or "entity"
    if norm_type == "person":
        return f"person::{stripped}"
    compact = _ENTITY_KEY_STRIP_RE.sub("", stripped)
    canonical = _NON_PERSON_ALIASES.get(compact, compact or stripped)
    return f"nonperson::{canonical}"


_ITEM_UNIT_SIG_RE = re.compile(
    r"(?<![a-z0-9_])([+-]?\d+(?:\.\d+)*)"
    r"(?:(\s*(?:ms|sec|secs|seconds|second|min|mins|minutes|minute|"
    r"hr|hrs|hours|hour|kib|mib|gib|tib|pib|kbps|mbps|gbps|tbps|"
    r"kb|mb|gb|tb|pb|hz|khz|mhz|ghz|kg|mg|usd|eur|gbp|s|h|b|g|%)(?!\w))|([a-z%]+))",
    re.IGNORECASE,
)


def _item_id_unit_sig(content: str) -> tuple[str, ...]:
    """Extract ordered case-sensitive unit-bearing quantities so '10 MB' != '10 Mb' in item_id."""
    norm = (content or "").replace("\u2212", "-").replace("\u2013", "-")
    return tuple(
        f"{m.group(1)}{(m.group(2) or m.group(3) or '').strip()}"
        for m in _ITEM_UNIT_SIG_RE.finditer(norm)
    )


def item_id(mem_type: str, content: str) -> str:
    """Stable id from (type, content) preserving case-sensitive unit quantities before ref_map."""
    unit_sig = _item_id_unit_sig(content)
    raw = f"{mem_type}|{content.strip().lower()}"
    if unit_sig:
        raw = f"{raw}|u={','.join(unit_sig)}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def entity_id(name: str) -> str:
    return "ent-" + hashlib.sha256(name.strip().lower().encode()).hexdigest()[:14]


@dataclass
class ExtractedItem:
    type: str  # Penfield memory_type
    content: str
    importance: float = 0.6
    confidence: float = 0.8
    tags: list[str] = field(default_factory=list)
    id: str = ""
    note_type: str = ""
    title: str = ""
    source_conversation_id: str | None = None
    source: str | None = None
    created_at: str | None = None
    source_conversation_ids: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.id:
            self.id = item_id(self.type, self.content)
        if not self.note_type:
            if self.type == "conversation":
                self.note_type = "decision"
            elif "preference" in self.tags:
                self.note_type = "preference"
            else:
                self.note_type = self.type
        if not self.source_conversation_ids and self.source_conversation_id:
            qual = (
                f"{self.source}::{self.source_conversation_id}"
                if self.source
                else self.source_conversation_id
            )
            self.source_conversation_ids = [qual]


@dataclass
class Entity:
    name: str
    type: str
    facts: list[str] = field(default_factory=list)
    id: str = ""

    def __post_init__(self) -> None:
        if not self.id:
            self.id = entity_id(canonical_entity_key(self.name, self.type))


@dataclass
class Relationship:
    from_id: str
    to_id: str
    type: str
    confidence: float = 0.8


@dataclass
class ExtractionResult:
    conversation_id: str
    items: list[ExtractedItem] = field(default_factory=list)
    entities: list[Entity] = field(default_factory=list)
    relationships: list[Relationship] = field(default_factory=list)
    skip_reason: str | None = None
    error: str | None = None
    from_cache: bool = False
    budget_exceeded: bool = False
    filtered_items_count: int = 0


def load_prompt() -> str:
    return _PROMPT_PATH.read_text(encoding="utf-8")


def load_link_prompt() -> str:
    return _LINK_PROMPT_PATH.read_text(encoding="utf-8")


def render_conversation(conv: NormalizedConversation) -> str:
    lines = [f"TITLE: {conv.title}", f"DATE: {conv.created_at}", ""]
    for m in conv.messages:
        lines.append(f"{m.role.upper()}: {m.content}")
    for a in conv.artifacts:
        lines.append(f"\n[ARTIFACT {a.title}]\n{a.content}")
    for att in conv.attachments:
        att_text = (att.extracted_text or "").strip()
        if att_text:
            att_name = (att.filename or "").strip() or "attachment"
            lines.append(f"\n[ATTACHMENT {att_name}]\n{att_text}")
    return "\n".join(lines)


def _slice_oversized_line(
    ln: str,
    *,
    body_limit: int,
    body_token_limit: float,
    overlap: int,
) -> list[str]:
    """Slice one oversized line into chunks bounded by char and CJK-aware token caps in O(N)."""
    out: list[str] = []
    n = len(ln)
    pos = 0
    # Worst-case character cost is 1.5 tokens/char (CJK), so this many chars always fit.
    safe_min_chars = max(1, int(body_token_limit / 1.5))
    max_ov_by_toks = max(0, int((body_token_limit * 0.1) / 1.5))
    while pos < n:
        hi = min(n, pos + body_limit)
        if estimate_token_float(ln[pos:hi]) <= body_token_limit:
            end = hi
        else:
            lo = min(hi, pos + safe_min_chars)
            lo_toks = estimate_token_float(ln[pos:lo])
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                delta = estimate_token_float(ln[lo:mid])
                if lo_toks + delta <= body_token_limit:
                    lo = mid
                    lo_toks += delta
                else:
                    hi = mid
            end = max(pos + 1, lo)
        out.append(ln[pos:end])
        if end >= n:
            break
        ov = min(overlap, (end - pos) // 10, max_ov_by_toks)
        pos = max(pos + 1, end - ov)
    return out


def _chunks(text: str, chunk_chars: int = _CHUNK_CHARS) -> list[str]:
    """Split oversized transcripts at line/turn boundaries within char and CJK-aware token caps."""
    limit = max(2000, chunk_chars)
    token_limit = max(600, limit // 3)
    if len(text) <= limit and estimate_tokens(text) <= token_limit:
        return [text]
    overlap = min(2000, limit // 10)
    # Reserve enough room for `[Part 9999/9999 of a longer conversation — ...]\n\n`.
    header_reserve = 112
    body_limit = max(1200, limit - header_reserve)
    body_token_limit = float(max(500, token_limit - 40))
    lines = text.splitlines(keepends=True)

    raw_chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    cur_toks = 0.0
    for ln in lines:
        ln_len = len(ln)
        ln_toks = estimate_token_float(ln)
        if ln_len > body_limit or ln_toks > body_token_limit:
            if cur:
                raw_chunks.append("".join(cur))
                cur, cur_len, cur_toks = [], 0, 0.0
            raw_chunks.extend(
                _slice_oversized_line(
                    ln,
                    body_limit=body_limit,
                    body_token_limit=body_token_limit,
                    overlap=overlap,
                )
            )
            continue
        if cur and (cur_len + ln_len > body_limit or cur_toks + ln_toks > body_token_limit):
            raw_chunks.append("".join(cur))
            # Retain trailing lines only when overlap + next line fits BOTH char and token limits!
            max_tail = min(overlap, max(0, body_limit - ln_len))
            max_tail_toks = min(body_token_limit * 0.1, max(0.0, body_token_limit - ln_toks))
            tail: list[str] = []
            tail_len = 0
            tail_toks = 0.0
            for prev in reversed(cur):
                p_len = len(prev)
                p_toks = estimate_token_float(prev)
                if tail_len + p_len > max_tail or tail_toks + p_toks > max_tail_toks:
                    break
                tail.append(prev)
                tail_len += p_len
                tail_toks += p_toks
            tail.reverse()
            cur = tail
            cur_len = tail_len
            cur_toks = tail_toks
        cur.append(ln)
        cur_len += ln_len
        cur_toks += ln_toks
    if cur:
        raw_chunks.append("".join(cur))

    total = len(raw_chunks)
    if total <= 1:
        return raw_chunks or [text]
    out_chunks: list[str] = []
    for idx, chunk in enumerate(raw_chunks, 1):
        hdr = (
            f"[Part {idx}/{total} of a longer conversation — "
            "extract only final durable outcomes]\n\n"
        )
        avail = max(1, limit - len(hdr))
        out_chunks.append(hdr + chunk[:avail])
    return out_chunks


def parse_response(
    raw: str,
    conv_id: str,
    *,
    source: str | None = None,
    created_at: str | None = None,
    min_content_chars: int = 0,
    min_words: int = 0,
) -> ExtractionResult:
    data = _loads_lenient(raw)
    result = ExtractionResult(conversation_id=conv_id)
    if not isinstance(data, dict):
        result.error = "unparseable LLM response"
        result.skip_reason = "unparseable LLM response"
        return result
    recognized_keys = set(_CATEGORY_TYPE) | {"entities", "relationships", "skip_reason"}
    if not data or not any(k in recognized_keys for k in data):
        result.error = "empty LLM response"
        result.skip_reason = "empty LLM response"
        return result
    if data.get("skip_reason"):
        result.skip_reason = str(data["skip_reason"])
    ref_map: dict[str, str] = {}  # "category[index]" -> item.id, for resolving relationships
    for category, (mem_type, note_type) in _CATEGORY_TYPE.items():
        raw_cat = data.get(category)
        if raw_cat is None:
            continue
        if not isinstance(raw_cat, list):
            result.error = f"invalid {category} payload: expected list"
            result.skip_reason = result.error
            return result
        for i, raw_item in enumerate(raw_cat):
            content, item_err = _item_content_strict(raw_item, category=category)
            if item_err is not None:
                result.error = f"invalid {category}[{i}]: {item_err}"
                result.skip_reason = result.error
                return result
            if not content:
                continue
            item = raw_item if isinstance(raw_item, dict) else {}

            # Deterministic signal-hygiene gate: drop thin fragments and explicitly low-scored items
            if min_content_chars > 0 and effective_content_length(content) < min_content_chars:
                result.filtered_items_count += 1
                continue
            if min_words > 0 and count_words(content) < min_words:
                result.filtered_items_count += 1
                continue
            raw_imp = item.get("importance")
            raw_conf = item.get("confidence")
            imp = _clamp01(raw_imp, 0.6)
            conf = _clamp01(raw_conf, 0.8)
            if raw_imp is not None and imp < 0.25:
                result.filtered_items_count += 1
                continue
            if raw_conf is not None and conf < 0.3:
                result.filtered_items_count += 1
                continue

            raw_tags: list[str] = ["imported"]
            if source:
                raw_tags.append(source)
            if category == "preferences":
                raw_tags.append("preference")
            llm_tags = item.get("tags")
            if isinstance(llm_tags, list):
                raw_tags.extend(str(t) for t in llm_tags if isinstance(t, str) and t.strip())
            elif isinstance(llm_tags, str) and llm_tags.strip():
                raw_tags.extend(t.strip() for t in llm_tags.split(",") if t.strip())
            tags = normalize_tags(raw_tags) or ["imported"]

            raw_title = item.get("title")
            clean_title = raw_title.strip() if isinstance(raw_title, str) else ""
            obj = ExtractedItem(
                type=mem_type,
                content=content,
                importance=imp,
                confidence=conf,
                tags=tags,
                note_type=note_type,
                title=clean_title,
                source_conversation_id=conv_id,
                source=source,
                created_at=created_at,
            )
            result.items.append(obj)
            ref_map[f"{category}[{i}]"] = obj.id
    raw_entities = data.get("entities")
    if raw_entities is not None and not isinstance(raw_entities, list):
        result.error = "invalid entities payload: expected list"
        result.skip_reason = result.error
        return result
    for ent in raw_entities or []:
        if isinstance(ent, dict) and isinstance(ent.get("name"), str) and ent["name"].strip():
            raw_facts = ent.get("facts")
            if isinstance(raw_facts, str):
                facts = [raw_facts.strip()] if raw_facts.strip() else []
            elif isinstance(raw_facts, list):
                facts = [f.strip() for f in raw_facts if isinstance(f, str) and f.strip()]
            else:
                facts = []
            ent_name = ent["name"].strip()
            ent_type = str(ent.get("type") or "entity")
            result.entities.append(
                Entity(
                    name=ent_name,
                    type=ent_type,
                    facts=facts,
                )
            )
    raw_rels = data.get("relationships")
    if raw_rels is not None and not isinstance(raw_rels, list):
        result.error = "invalid relationships payload: expected list"
        result.skip_reason = result.error
        return result
    for rel in raw_rels or []:
        if not isinstance(rel, dict):
            continue
        rtype = str(rel.get("type", "")).strip()
        src, dst = ref_map.get(str(rel.get("from"))), ref_map.get(str(rel.get("to")))
        if src and dst and src != dst and rtype in VALID_REL_TYPES:
            result.relationships.append(
                Relationship(src, dst, rtype, _clamp01(rel.get("confidence"), 0.7))
            )
    return result


def _result_to_cache_dict(res: ExtractionResult) -> dict[str, Any]:
    return {
        "conversation_id": res.conversation_id,
        "skip_reason": res.skip_reason,
        "filtered_items_count": res.filtered_items_count,
        "items": [
            {
                "id": it.id,
                "type": it.type,
                "note_type": it.note_type,
                "title": it.title,
                "content": it.content,
                "importance": it.importance,
                "confidence": it.confidence,
                "tags": it.tags,
                "source_conversation_id": it.source_conversation_id,
                "source_conversation_ids": list(it.source_conversation_ids),
                "source": it.source,
                "created_at": it.created_at,
            }
            for it in res.items
        ],
        "entities": [
            {"id": e.id, "name": e.name, "type": e.type, "facts": e.facts} for e in res.entities
        ],
        "relationships": [
            {
                "from_id": r.from_id,
                "to_id": r.to_id,
                "type": r.type,
                "confidence": r.confidence,
            }
            for r in res.relationships
        ],
    }


def _result_from_cache_dict(
    data: dict[str, Any],
    conv_id: str,
    *,
    source: str | None = None,
    created_at: str | None = None,
) -> ExtractionResult:
    res = ExtractionResult(
        conversation_id=conv_id,
        skip_reason=data.get("skip_reason"),
        from_cache=True,
        filtered_items_count=int(data.get("filtered_items_count") or 0),
    )
    for it in data.get("items") or []:
        if isinstance(it, dict) and it.get("content"):
            raw_imp = it.get("importance")
            raw_conf = it.get("confidence")
            eff_src = source if source is not None else it.get("source")
            qual_cid = f"{eff_src}::{conv_id}" if eff_src else conv_id
            res.items.append(
                ExtractedItem(
                    type=str(it.get("type") or "fact"),
                    content=str(it["content"]),
                    importance=_clamp01(raw_imp, 0.6) if raw_imp is not None else 0.6,
                    confidence=_clamp01(raw_conf, 0.8) if raw_conf is not None else 0.8,
                    tags=list(it.get("tags") or ["imported"]),
                    id=str(it.get("id") or ""),
                    note_type=str(it.get("note_type") or ""),
                    title=str(it.get("title") or "").strip(),
                    source_conversation_id=conv_id,
                    source=eff_src,
                    created_at=created_at if created_at is not None else it.get("created_at"),
                    source_conversation_ids=[qual_cid],
                )
            )
    for e in data.get("entities") or []:
        if isinstance(e, dict) and e.get("name"):
            res.entities.append(
                Entity(
                    name=str(e["name"]),
                    type=str(e.get("type") or "entity"),
                    facts=list(e.get("facts") or []),
                    id=str(e.get("id") or ""),
                )
            )
    for r in data.get("relationships") or []:
        if isinstance(r, dict) and r.get("from_id") and r.get("to_id") and r.get("type"):
            rtype_c = str(r["type"]).strip()
            if rtype_c not in VALID_REL_TYPES:
                continue
            raw_rconf = r.get("confidence")
            res.relationships.append(
                Relationship(
                    from_id=str(r["from_id"]),
                    to_id=str(r["to_id"]),
                    type=rtype_c,
                    confidence=_clamp01(raw_rconf, 0.8) if raw_rconf is not None else 0.8,
                )
            )
    return res


def extract_conversation(
    conv: NormalizedConversation,
    provider: LLMProvider,
    prompt: str | None = None,
    *,
    cache: ExtractCache | None = None,
    chunk_chars: int | None = None,
    min_content_chars: int = 40,
    min_words: int = 6,
    stop_event: threading.Event | None = None,
) -> ExtractionResult:
    if conv.do_not_remember:
        return ExtractionResult(
            conversation_id=conv.id,
            skip_reason="excluded: do_not_remember",
        )
    from ..util import sanitize_error_text

    prompt = prompt or load_prompt()
    text = render_conversation(conv)
    effective_chunk = chunk_chars if chunk_chars is not None else provider.get_chunk_chars()
    prompt_digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]

    cache_key: str | None = None
    if cache is not None:
        cache_key = compute_cache_key(
            f"{PROMPT_VERSION}|{provider.name}",
            provider.model,
            text,
            prompt_hash=prompt_digest,
            chunk_chars=effective_chunk,
            source=conv.source or "",
            min_content_chars=min_content_chars,
            min_words=min_words,
            min_importance=0.25,
            min_confidence=0.3,
        )
        hit = cache.get(cache_key)
        if hit is not None:
            return _result_from_cache_dict(
                hit,
                conv.id,
                source=conv.source,
                created_at=conv.created_at,
            )

    if stop_event is not None and stop_event.is_set():
        return ExtractionResult(
            conversation_id=conv.id,
            skip_reason="stopped: budget cap reached",
            error="budget cap reached",
            budget_exceeded=True,
        )

    merged = ExtractionResult(conversation_id=conv.id)
    skip_reasons: list[str] = []
    errors: list[str] = []
    chunks_list = _chunks(text, effective_chunk)
    multi_chunk = len(chunks_list) > 1
    for chunk_idx, chunk in enumerate(chunks_list):
        chunk_key: str | None = None
        if multi_chunk and cache is not None:
            chunk_key = compute_cache_key(
                f"{PROMPT_VERSION}|chunk:{chunk_idx}/{len(chunks_list)}|{provider.name}",
                provider.model,
                chunk,
                prompt_hash=prompt_digest,
                chunk_chars=effective_chunk,
                source=conv.source or "",
                min_content_chars=min_content_chars,
                min_words=min_words,
                min_importance=0.25,
                min_confidence=0.3,
            )
            chunk_hit = cache.get(chunk_key)
            if chunk_hit is not None:
                part_cached = _result_from_cache_dict(
                    chunk_hit,
                    conv.id,
                    source=conv.source,
                    created_at=conv.created_at,
                )
                merged.items.extend(part_cached.items)
                merged.entities.extend(part_cached.entities)
                merged.relationships.extend(part_cached.relationships)
                merged.filtered_items_count += part_cached.filtered_items_count
                if part_cached.skip_reason:
                    skip_reasons.append(part_cached.skip_reason)
                continue

        if stop_event is not None and stop_event.is_set():
            return ExtractionResult(
                conversation_id=conv.id,
                skip_reason="stopped: budget cap reached",
                error="budget cap reached",
                budget_exceeded=True,
            )
        try:
            raw = provider.extract(prompt, chunk)
        except BudgetExceededError as exc:
            if stop_event is not None:
                stop_event.set()
            return ExtractionResult(
                conversation_id=conv.id,
                skip_reason=str(exc),
                error=str(exc),
                budget_exceeded=True,
            )
        except Exception as exc:  # noqa: BLE001 - one conversation's failure isn't fatal
            # Quarantine failed multi-chunk conversation: never emit partial first-chunk items!
            safe_exc = sanitize_error_text(str(exc))
            return ExtractionResult(
                conversation_id=conv.id,
                skip_reason=f"llm error: {safe_exc}",
                error=f"llm error: {safe_exc}",
            )
        part = parse_response(
            raw,
            conv.id,
            source=conv.source,
            created_at=conv.created_at,
            min_content_chars=min_content_chars,
            min_words=min_words,
        )
        if part.error:
            errors.append(part.error)
            continue
        if multi_chunk and cache is not None and chunk_key is not None:
            cache.set(chunk_key, _result_to_cache_dict(part))
        merged.items.extend(part.items)
        merged.entities.extend(part.entities)
        merged.relationships.extend(part.relationships)
        merged.filtered_items_count += part.filtered_items_count
        if part.skip_reason:
            skip_reasons.append(part.skip_reason)
    if errors:
        # Quarantine failed multi-chunk conversation so partial items are never persisted/cached.
        return ExtractionResult(
            conversation_id=conv.id,
            skip_reason=errors[0],
            error=errors[0],
        )
    if not merged.items and skip_reasons:
        merged.skip_reason = skip_reasons[0]

    # NEVER cache provider failures or unparseable LLM responses!
    if cache is not None and cache_key is not None and not merged.error:
        cache.set(cache_key, _result_to_cache_dict(merged))
    return merged


def extract_conversations(
    conversations: list[NormalizedConversation],
    provider: LLMProvider,
    prompt: str | None = None,
    concurrency: int = 4,
    on_done: Callable[[], None] | None = None,
    *,
    cache: ExtractCache | None = None,
    chunk_chars: int | None = None,
    min_content_chars: int = 40,
    min_words: int = 6,
) -> list[ExtractionResult]:
    """Extract many conversations concurrently with optional per-conversation SHA256 cache."""
    prompt = prompt or load_prompt()
    effective_chunk = chunk_chars if chunk_chars is not None else provider.get_chunk_chars()
    results: list[ExtractionResult | None] = [None] * len(conversations)
    workers = max(1, concurrency)
    stop_event = threading.Event()
    if workers == 1:
        for i, conv in enumerate(conversations):
            results[i] = extract_conversation(
                conv,
                provider,
                prompt,
                cache=cache,
                chunk_chars=effective_chunk,
                min_content_chars=min_content_chars,
                min_words=min_words,
                stop_event=stop_event,
            )
            if on_done:
                on_done()
        return [r for r in results if r is not None]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(
                extract_conversation,
                conv,
                provider,
                prompt,
                cache=cache,
                chunk_chars=effective_chunk,
                min_content_chars=min_content_chars,
                min_words=min_words,
                stop_event=stop_event,
            ): i
            for i, conv in enumerate(conversations)
        }
        for fut in as_completed(futures):
            results[futures[fut]] = fut.result()
            if on_done:
                on_done()
    return [r for r in results if r is not None]


# -- Pass 2: Cross-conversation graph linking -------------------------
def _group_items_for_pass2(
    items: list[ExtractedItem],
    entities: list[Any],
    *,
    max_group_size: int = 15,
) -> list[tuple[str, list[ExtractedItem]]]:
    """Group distilled items across different conversations by shared entity or topic tag."""
    from .consolidate import entity_matches_text

    buckets: dict[str, list[ExtractedItem]] = {}

    def _conv_scope(it: ExtractedItem) -> tuple[str, str] | None:
        if not it.source_conversation_id:
            return None
        return (it.source or "", it.source_conversation_id)

    for ent in entities:
        name = str(getattr(ent, "name", "")).strip()
        aliases = [str(a).strip() for a in (getattr(ent, "aliases", None) or []) if a]
        candidates = [c for c in [name, *aliases] if c]
        if not candidates:
            continue
        matched = [it for it in items if entity_matches_text(candidates, it.content)]
        convs = {sc for it in matched if (sc := _conv_scope(it)) is not None}
        if len(matched) >= 2 and (len(convs) >= 2 or not convs):
            buckets[f"entity:{name.lower()}"] = matched

    by_tag: dict[str, list[ExtractedItem]] = {}
    for it in items:
        for t in it.tags:
            tl = t.lower()
            if tl and tl not in _GENERIC_TAGS:
                by_tag.setdefault(tl, []).append(it)
    for tag, matched in by_tag.items():
        convs = {sc for it in matched if (sc := _conv_scope(it)) is not None}
        if len(matched) >= 2 and (len(convs) >= 2 or not convs):
            buckets[f"tag:{tag}"] = matched

    # Overlapping sliding windows (stride = max_group_size - 3) so chronological boundary edges
    # are never missed across adjacent windows; recheck distinct conversations per window!
    groups: list[tuple[str, list[ExtractedItem]]] = []
    seen_sets: set[frozenset[str]] = set()
    stride = max(1, max_group_size - 3)
    for label, matched in sorted(buckets.items()):
        ordered = sorted(matched, key=lambda x: (x.created_at or "", x.id))
        if len(ordered) <= max_group_size:
            windows = [ordered]
        else:
            windows = [
                ordered[start : start + max_group_size]
                for start in range(0, len(ordered), stride)
                if len(ordered[start : start + max_group_size]) >= 2
            ]
        for batch in windows:
            win_convs = {sc for it in batch if (sc := _conv_scope(it)) is not None}
            if win_convs and len(win_convs) < 2:
                continue
            sig = frozenset(it.id for it in batch)
            if sig in seen_sets:
                continue
            seen_sets.add(sig)
            groups.append((label, batch))
    return groups


def _render_pass2_group(label: str, items: list[ExtractedItem]) -> str:
    lines = [f"GROUP: {label}", ""]
    for it in items:
        date = (it.created_at or "")[:10] or "unknown"
        conv_ref = it.source_conversation_id or "unknown"
        lines.append(f"[{it.id}] ({it.note_type}, date={date}, conv={conv_ref})")
        lines.append(it.content.strip())
        lines.append("")
    return "\n".join(lines)


def _link_single_group(
    label: str,
    batch: list[ExtractedItem],
    provider: LLMProvider,
    prompt: str,
    cache: ExtractCache | None,
    stop_event: threading.Event | None = None,
) -> tuple[list[Relationship], str | None, bool]:
    rendered = _render_pass2_group(label, batch)
    by_id = {it.id: it for it in batch}
    prompt_digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]

    cache_key: str | None = None
    if cache is not None:
        cache_key = compute_cache_key(
            f"{LINK_PROMPT_VERSION}|{provider.name}",
            provider.model,
            rendered,
            prompt_hash=prompt_digest,
        )
        hit = cache.get(cache_key)
        if hit is not None:
            out_cached: list[Relationship] = []
            for r in hit.get("relationships") or []:
                if not isinstance(r, dict):
                    continue
                rtype_c = str(r.get("type") or "").strip()
                if rtype_c not in VALID_REL_TYPES:
                    continue
                raw_conf = r.get("confidence")
                out_cached.append(
                    Relationship(
                        from_id=str(r["from_id"]),
                        to_id=str(r["to_id"]),
                        type=rtype_c,
                        confidence=_clamp01(raw_conf, 0.8) if raw_conf is not None else 0.8,
                    )
                )
            return out_cached, None, False

    if stop_event is not None and stop_event.is_set():
        return [], f"pass2 stopped ({label}): budget cap reached", True

    try:
        raw = provider.extract(prompt, rendered)
    except BudgetExceededError as exc:
        if stop_event is not None:
            stop_event.set()
        return [], f"pass2 budget cap reached ({label}): {exc}", True
    except Exception as exc:  # noqa: BLE001
        from ..util import sanitize_error_text

        return [], f"pass2 llm error ({label}): {sanitize_error_text(str(exc))}", False

    data = _loads_lenient(raw)
    if not isinstance(data, dict):
        return [], f"pass2 unparseable LLM response ({label})", False

    raw_rels = data.get("relationships")
    if not isinstance(raw_rels, list):
        return [], f"pass2 invalid relationships payload ({label}): expected list", False

    rels: list[Relationship] = []
    for rel in raw_rels:
        if not isinstance(rel, dict):
            continue
        src = str(rel.get("from") or "").strip()
        dst = str(rel.get("to") or "").strip()
        rtype = str(rel.get("type") or "").strip()
        if src not in by_id or dst not in by_id or src == dst or rtype not in VALID_REL_TYPES:
            continue
        src_conv = (by_id[src].source or "", by_id[src].source_conversation_id or "")
        dst_conv = (by_id[dst].source or "", by_id[dst].source_conversation_id or "")
        if src_conv[1] and dst_conv[1] and src_conv == dst_conv:
            continue
        rels.append(Relationship(src, dst, rtype, _clamp01(rel.get("confidence"), 0.8)))

    if cache is not None and cache_key is not None:
        cache.set(
            cache_key,
            {
                "group": label,
                "relationships": [
                    {
                        "from_id": r.from_id,
                        "to_id": r.to_id,
                        "type": r.type,
                        "confidence": r.confidence,
                    }
                    for r in rels
                ],
            },
        )
    return rels, None, False


def link_cross_conversation(
    items: list[ExtractedItem],
    entities: list[Any],
    provider: LLMProvider,
    *,
    prompt: str | None = None,
    cache: ExtractCache | None = None,
    concurrency: int = 4,
    errors_out: list[str] | None = None,
    budget_hit_out: list[str] | None = None,
) -> list[Relationship]:
    """Pass 2: discover cross-conversation relationships across shared entity/tag groups."""
    groups = _group_items_for_pass2(items, entities)
    if not groups:
        return []
    link_prompt = prompt or load_link_prompt()
    found: dict[tuple[str, str, str], Relationship] = {}
    stop_event = threading.Event()

    workers = max(1, concurrency)
    if workers == 1:
        for label, batch in groups:
            rels, err, cap_hit = _link_single_group(
                label, batch, provider, link_prompt, cache, stop_event
            )
            if err and errors_out is not None:
                errors_out.append(err)
            if cap_hit and budget_hit_out is not None:
                budget_hit_out.append(err or label)
            for rel in rels:
                found[(rel.from_id, rel.to_id, rel.type)] = rel
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [
                pool.submit(
                    _link_single_group, label, batch, provider, link_prompt, cache, stop_event
                )
                for label, batch in groups
            ]
            for fut in as_completed(futs):
                rels, err, cap_hit = fut.result()
                if err and errors_out is not None:
                    errors_out.append(err)
                if cap_hit and budget_hit_out is not None:
                    budget_hit_out.append(err or "budget cap reached")
                for rel in rels:
                    found[(rel.from_id, rel.to_id, rel.type)] = rel

    return list(found.values())


def conversations_from_vault(
    vault_dir: Path, *, include_group_chats: bool = False
) -> list[NormalizedConversation]:
    """Read conversation notes from an existing local vault so ``extract <vault>`` works."""
    notes = read_vault(Path(vault_dir))
    convs: list[NormalizedConversation] = []
    allowed_types = (
        ("conversation", "design_chat", "group_chat")
        if include_group_chats
        else ("conversation", "design_chat")
    )
    for n in notes:
        if n.parse_error or n.is_meta_note:
            continue
        if n.note_type not in allowed_types:
            continue
        rel_sha = n.frontmatter.get("liberate_rel_sha256")
        alt_sha = n.frontmatter.get("liberate_alt_branches_sha256")
        body = strip_relationships_section(
            n.body,
            expected_rel_sha=rel_sha if isinstance(rel_sha, str) else None,
        )
        body, _alt_mismatch, alt_unclosed = strip_alternate_branches_strict(
            body,
            expected_alt_sha=alt_sha if isinstance(alt_sha, str) else None,
        )
        if alt_unclosed:
            print(
                f"Warning: skipping {n.rel_path} — missing or unclosed alternate-branches "
                "marker detected.",
                file=sys.stderr,
            )
            continue
        body = body.strip()
        if not body:
            continue
        raw_msg_cnt = n.frontmatter.get("messages")
        if isinstance(raw_msg_cnt, bool) or raw_msg_cnt is None:
            msg_count = 2
        elif isinstance(raw_msg_cnt, float) and not math.isfinite(raw_msg_cnt):
            msg_count = 2
        else:
            try:
                msg_count = max(1, int(raw_msg_cnt))
            except (TypeError, ValueError, OverflowError):
                msg_count = 2
        convs.append(
            NormalizedConversation(
                id=n.id,
                source=n.source or "vault",
                title=n.title,
                created_at=str(n.frontmatter.get("created") or ""),
                updated_at=str(n.frontmatter.get("updated") or ""),
                kind="conversation",
                messages=[NormalizedMessage(role="user", content=body)],
                message_count=msg_count,
                user_word_count=count_words(body),
                do_not_remember=is_dnr_flagged(n.frontmatter.get("do_not_remember")),
                metadata={
                    "source_vault_path": n.rel_path,
                    "slug": n.slug,
                    "shared": bool(n.frontmatter.get("shared")),
                },
            )
        )
    return convs


# -- helpers ----------------------------------------------------------
def _clamp01(value, default: float) -> float:
    """Coerce to a finite float in [0.0, 1.0]; fall back to default on bad/NaN input."""
    if value is None or isinstance(value, bool):
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    return max(0.0, min(1.0, num))


_EXPECTED_EXTRACT_KEYS = set(_CATEGORY_TYPE) | {"entities", "relationships", "skip_reason"}


def _loads_lenient(raw: str):
    if not isinstance(raw, str):
        return None
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        pass
    decoder = json.JSONDecoder()
    candidates: list[dict[str, Any]] = []
    pos = 0
    n = len(raw)
    while pos < n:
        idx = raw.find("{", pos)
        if idx == -1:
            break
        try:
            obj, end = decoder.raw_decode(raw, idx)
        except json.JSONDecodeError:
            pos = idx + 1
            continue
        if isinstance(obj, dict):
            if any(k in _EXPECTED_EXTRACT_KEYS for k in obj):
                return obj
            candidates.append(obj)
        pos = max(idx + 1, end)
    return candidates[0] if candidates else None


def _item_content_strict(raw_item: Any, *, category: str = "") -> tuple[str, str | None]:
    """Validate item schema strictly: category-aware, non-blank strings only."""
    if isinstance(raw_item, str):
        stripped = raw_item.strip()
        if not stripped:
            return "", "blank string item"
        return stripped, None
    if not isinstance(raw_item, dict):
        return "", f"expected string or object item, got {type(raw_item).__name__}"
    if "content" in raw_item:
        val = raw_item["content"]
        if not isinstance(val, str):
            return "", f"expected string 'content', got {type(val).__name__}"
        stripped = val.strip()
        if not stripped:
            return "", "blank 'content' field"
        return stripped, None
    has_corr_key = any(k in raw_item for k in ("wrong", "right", "why"))
    if not has_corr_key:
        return "", "missing required 'content' field"
    if category and category != "corrections":
        return "", "correction fields ('wrong'/'right') are only valid under 'corrections'"
    for fld in ("wrong", "right", "why"):
        if fld in raw_item and raw_item[fld] is not None and not isinstance(raw_item[fld], str):
            return "", f"expected string {fld!r}, got {type(raw_item[fld]).__name__}"
    wrong = (raw_item.get("wrong") or "").strip()
    right = (raw_item.get("right") or "").strip()
    why = (raw_item.get("why") or "").strip()
    if not wrong or not right:
        return "", "correction item requires non-blank 'wrong' and 'right' strings"
    if why:
        return f"Wrong: {wrong}\nRight: {right}\nWhy: {why}".strip(), None
    return f"Correction: {wrong} -> {right}".strip(), None


def _item_content(raw_item) -> str:
    text, err = _item_content_strict(raw_item)
    return "" if err is not None else text
