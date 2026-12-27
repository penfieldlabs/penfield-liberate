"""Consolidation: conservative entity resolution + dedup + relationship assembly (ADR-0006).

Two-level entity resolution:
- ``person`` entities: exact lowercased match ONLY (ADR-0006: never auto-merge people;
  fuzzy matches go to ``merge_candidates`` for human review).
- Non-person entities (technology, tool, project, company, concept): safe canonical
  punctuation/casing normalization (e.g. ``Next.js`` / ``NextJS``, ``PostgreSQL`` /
  ``Postgres``) while still surfacing fuzzy near-matches in ``merge_candidates``.

Content deduped by hash. Relationships are LLM-drawn item<->item edges (Pass 1 + Pass 2)
plus deterministic item->entity ``references`` edges; endpoints validated against surviving nodes.
"""

from __future__ import annotations

import difflib
import functools
import re
import sys
from dataclasses import dataclass, field, replace

from ..schema import normalize_tags
from .extract import (
    ExtractedItem,
    ExtractionResult,
    Relationship,
    canonical_entity_key,
    entity_id,
)

_FUZZY_RATIO = 0.86
_NEAR_DUP_JACCARD = 0.85
_CONTENT_TOK_RE = re.compile(r"(?:\.[a-z0-9]+|[a-z0-9_]+(?:[+#]+)?|\w+)", re.UNICODE)
_TECH_SYMBOL_RE = re.compile(
    r"(?:(?<!\w)\.net\b|\b(?:c\+\+|c#|f#|g\+\+|objective-c|obj-c|c)(?![a-z0-9_+#]))",
    re.IGNORECASE,
)
_SIGNED_UNIT_NUMBER_RE = re.compile(
    r"(?<![a-z0-9_])([+-]?\d+(?:\.\d+)*)"
    r"(?:(\s*(?:ms|sec|secs|seconds|second|min|mins|minutes|minute|"
    r"hr|hrs|hours|hour|kib|mib|gib|tib|pib|kbps|mbps|gbps|tbps|"
    r"kb|mb|gb|tb|pb|hz|khz|mhz|ghz|kg|mg|usd|eur|gbp|s|h|b|g|%)(?!\w))|([a-z%]+))?",
    re.IGNORECASE,
)
_NEG_SKIP_STOPWORDS: frozenset[str] = frozenset(
    {"the", "a", "an", "this", "that", "these", "those", "our", "my", "their", "your", "his", "her"}
)
_MONTH_WORDS: frozenset[str] = frozenset(
    {
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
        "jan",
        "feb",
        "mar",
        "apr",
        "jun",
        "jul",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
    }
)
_NEGATION_WORDS: frozenset[str] = frozenset(
    {
        "not",
        "never",
        "no",
        "none",
        "nothing",
        "neither",
        "nor",
        "dont",
        "doesnt",
        "didnt",
        "wont",
        "cannot",
        "cant",
        "isnt",
        "arent",
        "wasnt",
        "werent",
        "hasnt",
        "havent",
        "hadnt",
        "shouldnt",
        "wouldnt",
        "couldnt",
        "aint",
        "unsafe",
        "avoid",
        "without",
        "instead",
        "disable",
        "disabled",
        "enable",
        "enabled",
        "true",
        "false",
        "deprecated",
        "removed",
        "reject",
        "deny",
        "unless",
        "except",
        "all",
    }
)


def _entity_key(name: str, ent_type: str) -> str:
    """Person entities stay conservative (`person::<lower>`); non-person entities unify
    across minor type variations (`nonperson::<canonical>`) while preserving `+`, `#`,
    and Unicode word characters so C/C++/C# and non-Latin entities never collide."""
    return canonical_entity_key(name, ent_type)


@functools.lru_cache(maxsize=8192)
def _compiled_entity_patterns(
    candidates: tuple[str, ...],
) -> tuple[re.Pattern[str] | None, re.Pattern[str] | None]:
    """Compile and cache boundary-safe matchers for an entity's name + aliases once."""
    long_terms: list[str] = []
    acro_terms: list[str] = []
    for raw_c in candidates:
        cn = raw_c.strip()
        if len(cn) >= 3:
            long_terms.append(re.escape(cn.lower()))
        elif len(cn) == 2 and cn.isupper():
            acro_terms.append(re.escape(cn))
    long_pat = re.compile(rf"(?<!\w)(?:{'|'.join(long_terms)})(?!\w)") if long_terms else None
    acro_pat = re.compile(rf"(?<!\w)(?:{'|'.join(acro_terms)})(?!\w)") if acro_terms else None
    return long_pat, acro_pat


_WORD_TOK_INDEX_RE = re.compile(r"\w+", re.UNICODE)


def _compile_entity_matcher(
    candidates: list[str],
) -> tuple[re.Pattern[str] | None, re.Pattern[str] | None, set[str], bool]:
    """Return ``(long_pat, acro_pat, index_tokens, needs_full_scan)`` compiled once per entity."""
    norm = tuple(dict.fromkeys(c.strip() for c in candidates if c and c.strip()))
    long_pat, acro_pat = _compiled_entity_patterns(norm)
    index_tokens: set[str] = set()
    needs_full_scan = False
    for cn in norm:
        if len(cn) >= 3:
            toks = _WORD_TOK_INDEX_RE.findall(cn.lower())
            if toks:
                index_tokens.add(toks[0])
            else:
                needs_full_scan = True
        elif len(cn) == 2 and cn.isupper():
            toks = _WORD_TOK_INDEX_RE.findall(cn.lower())
            if toks:
                index_tokens.add(toks[0])
            else:
                needs_full_scan = True
    return long_pat, acro_pat, index_tokens, needs_full_scan


def entity_matches_text(candidates: list[str], text: str) -> bool:
    """Shared entity mention matcher for consolidation and Pass-2 grouping.

    - ``len >= 3``: case-insensitive boundary-safe match (supports ``C++``, ``.NET``, Unicode)
    - ``len == 2``: exact case-sensitive uppercase acronym only (prevents ``Go`` matching ``go``)
    """
    if not text:
        return False
    norm = tuple(dict.fromkeys(c.strip() for c in candidates if c and c.strip()))
    if not norm:
        return False
    long_pat, acro_pat = _compiled_entity_patterns(norm)
    if long_pat is not None and long_pat.search(text.lower()):
        return True
    if acro_pat is not None and acro_pat.search(text):
        return True
    return False


def _token_set(text: str) -> set[str]:
    return set(_CONTENT_TOK_RE.findall((text or "").lower()))


def _polarity_sig(text: str) -> tuple[frozenset[str], tuple[tuple[str, str], ...]]:
    """Polarity words PLUS ordered `(neg_word, next_content_word)` bigrams (negation scope)."""
    norm = (text or "").lower().replace("'", "").replace("\u2019", "")
    words = re.findall(r"[a-z]+", norm)
    neg_set = frozenset(w for w in words if w in _NEGATION_WORDS)
    bigrams: list[tuple[str, str]] = []
    n_words = len(words)
    for i, w in enumerate(words):
        if w not in _NEGATION_WORDS:
            continue
        j = i + 1
        while j < n_words and words[j] in _NEG_SKIP_STOPWORDS:
            j += 1
        bigrams.append((w, words[j] if j < n_words else ""))
    return neg_set, tuple(bigrams)


def _tech_symbol_sig(text: str) -> frozenset[str]:
    """Significant technology tokens (`C`, `C++`, `C#`, `F#`, `.NET`) requiring exact match."""
    return frozenset(m.group(0).lower() for m in _TECH_SYMBOL_RE.finditer(text or ""))


def _number_sig(text: str) -> tuple[str, ...]:
    """Ordered signed quantities + case-sensitive units (10 MB != 10 Mb, 10 != -10)."""
    norm = (text or "").replace("\u2212", "-").replace("\u2013", "-")
    out: list[str] = []
    for m in _SIGNED_UNIT_NUMBER_RE.finditer(norm):
        num = m.group(1)
        unit = (m.group(2) or m.group(3) or "").strip()
        out.append(f"{num}{unit}")
    return tuple(out)


def _month_sig(text: str) -> tuple[str, ...]:
    words = re.findall(r"[a-z]+", (text or "").lower())
    return tuple(w for w in words if w in _MONTH_WORDS)


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


@dataclass
class EntityProfile:
    name: str
    type: str
    facts: list[str] = field(default_factory=list)
    conversation_count: int = 0
    is_anchor: bool = False  # appears in >= profile_threshold conversations (an anchor node)
    id: str = ""
    aliases: list[str] = field(default_factory=list)
    source_conversation_ids: list[str] = field(default_factory=list)
    source: str = ""

    def __post_init__(self) -> None:
        if not self.id:
            self.id = entity_id(_entity_key(self.name, self.type))


@dataclass
class Consolidated:
    items: list[ExtractedItem] = field(default_factory=list)
    entities: list[EntityProfile] = field(default_factory=list)
    relationships: list[Relationship] = field(default_factory=list)
    merge_candidates: list[dict] = field(default_factory=list)


def _merge_item_metadata(target: ExtractedItem, dup: ExtractedItem) -> None:
    target.importance = max(target.importance, dup.importance)
    target.confidence = max(target.confidence, dup.confidence)
    if dup.tags:
        target.tags = normalize_tags([*(target.tags or []), *dup.tags]) or target.tags
    if not target.title and dup.title:
        target.title = dup.title
    if not target.source_conversation_id and dup.source_conversation_id:
        target.source_conversation_id = dup.source_conversation_id
    if not target.source and dup.source:
        target.source = dup.source
    if not target.created_at and dup.created_at:
        target.created_at = dup.created_at
    # Accumulate ALL contributing source-qualified conversation IDs deterministically!
    prov: set[str] = set(target.source_conversation_ids or [])
    if target.source_conversation_id and not prov:
        prov.add(
            f"{target.source}::{target.source_conversation_id}"
            if target.source
            else target.source_conversation_id
        )
    if dup.source_conversation_ids:
        prov.update(dup.source_conversation_ids)
    elif dup.source_conversation_id:
        prov.add(
            f"{dup.source}::{dup.source_conversation_id}"
            if dup.source
            else dup.source_conversation_id
        )
    target.source_conversation_ids = sorted(prov)


def consolidate(
    results: list[ExtractionResult],
    profile_threshold: int = 3,
    *,
    extra_relationships: list[Relationship] | None = None,
    prune_empty_entities: bool = True,
) -> Consolidated:
    out = Consolidated()

    _opposing_rel_types = frozenset({"supersedes", "contradicts", "disputes"})
    blocked_merge_pairs: set[frozenset[str]] = set()
    for r in results:
        for rel in r.relationships:
            if rel.type in _opposing_rel_types:
                blocked_merge_pairs.add(frozenset((rel.from_id, rel.to_id)))
    for rel in extra_relationships or []:
        if rel.type in _opposing_rel_types:
            blocked_merge_pairs.add(frozenset((rel.from_id, rel.to_id)))

    # -- Order-independent dedup by exact id + safe near-duplicate (Jaccard >= 0.85,
    #    same note_type, identical polarity/negation, ordered unit-numbers, and months) --
    all_items: list[ExtractedItem] = [item for r in results for item in r.items]
    ordered_items = sorted(
        all_items,
        key=lambda it: (
            -len(it.content),
            it.id,
            it.source_conversation_id or "",
            it.source or "",
        ),
    )

    id_remap: dict[str, str] = {}
    surviving_by_id: dict[str, ExtractedItem] = {}
    surviving_sigs: dict[
        str,
        tuple[
            str,
            set[str],
            tuple[str, ...],
            tuple[frozenset[str], tuple[tuple[str, str], ...]],
            frozenset[str],
            tuple[str, ...],
            tuple[str, ...],
            str,
        ],
    ] = {}

    for item in ordered_items:
        nt = item.note_type or item.type
        seq_toks = tuple(_CONTENT_TOK_RE.findall((item.content or "").lower()))
        toks = _token_set(item.content)
        pol = _polarity_sig(item.content)
        tech = _tech_symbol_sig(item.content)
        nums = _number_sig(item.content)
        months = _month_sig(item.content)
        src_cid = item.source_conversation_id or ""
        if item.id in id_remap:
            canonical_id = id_remap[item.id]
            if surviving_sigs[canonical_id][5] == nums:
                _merge_item_metadata(surviving_by_id[canonical_id], item)
                continue
            # Case-sensitive unit collision (e.g. "10 MB" vs "10 Mb"): keep both with distinct ID!
            import hashlib as _hl

            alt_id = _hl.sha256(f"{item.id}|{'|'.join(nums)}".encode()).hexdigest()[:16]
            if alt_id in surviving_by_id:
                _merge_item_metadata(surviving_by_id[alt_id], item)
                continue
            copied_alt = replace(
                item,
                id=alt_id,
                tags=list(item.tags),
                source_conversation_ids=list(item.source_conversation_ids),
            )
            surviving_by_id[alt_id] = copied_alt
            surviving_sigs[alt_id] = (nt, toks, seq_toks, pol, tech, nums, months, src_cid)
            continue
        matched_id: str | None = None
        if len(toks) >= 4:
            for cand_id, (
                cand_nt,
                cand_toks,
                cand_seq,
                cand_pol,
                cand_tech,
                cand_nums,
                cand_months,
                cand_src_cid,
            ) in surviving_sigs.items():
                # Never fuzzy-collapse distinct decisions from different chats (Pass 2 links them).
                if nt == "decision" and src_cid and cand_src_cid and src_cid != cand_src_cid:
                    continue
                if (
                    frozenset((item.id, cand_id)) not in blocked_merge_pairs
                    and cand_nt == nt
                    and cand_pol == pol
                    and cand_tech == tech
                    and cand_nums == nums
                    and cand_months == months
                    and _jaccard(toks, cand_toks) >= _NEAR_DUP_JACCARD
                    and difflib.SequenceMatcher(None, seq_toks, cand_seq).ratio() >= 0.90
                ):
                    matched_id = cand_id
                    break
        if matched_id is not None:
            id_remap[item.id] = matched_id
            _merge_item_metadata(surviving_by_id[matched_id], item)
        else:
            copied = replace(
                item,
                tags=list(item.tags),
                source_conversation_ids=list(item.source_conversation_ids),
            )
            surviving_by_id[copied.id] = copied
            surviving_sigs[copied.id] = (nt, toks, seq_toks, pol, tech, nums, months, src_cid)
            id_remap[copied.id] = copied.id

    out.items = list(surviving_by_id.values())
    kept_ids = set(surviving_by_id.keys())

    # -- two-level entity resolution (conservative for people, unified for non-people) --
    # Collect names/types/facts order-independently so forward vs reverse input is identical!
    # Single-word person names (e.g. "Alex") appearing in multiple conversations stay separate
    # (ADR-0006: never auto-merge uncertain people; surface them in merge_candidates).
    single_person_convs: dict[str, set[str]] = {}
    for r in results:
        for ent in r.entities:
            clean_name = ent.name.strip()
            if (
                clean_name
                and (ent.type or "").strip().lower() == "person"
                and len(clean_name.split()) == 1
            ):
                single_person_convs.setdefault(clean_name.lower(), set()).add(r.conversation_id)
    ambiguous_single_persons = {nm for nm, cids in single_person_convs.items() if len(cids) > 1}

    by_key: dict[str, EntityProfile] = {}
    name_candidates: dict[str, set[str]] = {}
    type_candidates: dict[str, set[str]] = {}
    fact_seen_lower: dict[str, set[str]] = {}
    appearances: dict[str, set[str]] = {}
    sources_by_key: dict[str, set[str]] = {}
    scoped_entity_ids: set[str] = set()
    for r in results:
        r_src = next((it.source for it in r.items if it.source), "")
        for ent in r.entities:
            clean_name = ent.name.strip()
            if not clean_name:
                continue
            if (
                ent.type or ""
            ).strip().lower() == "person" and clean_name.lower() in ambiguous_single_persons:
                key = f"person::ambig::{r.conversation_id}::{clean_name.lower()}"
            else:
                key = _entity_key(clean_name, ent.type)
            prof = by_key.get(key)
            if prof is None:
                prof = EntityProfile(name=clean_name, type=ent.type)
                by_key[key] = prof
                name_candidates[key] = set()
                type_candidates[key] = set()
                fact_seen_lower[key] = set()
            name_candidates[key].add(clean_name)
            if ent.type and ent.type.strip():
                type_candidates[key].add(ent.type.strip())
            seen_f = fact_seen_lower[key]
            for raw_f in ent.facts:
                fs = str(raw_f).strip()
                fl = fs.lower()
                if fs and fl not in seen_f:
                    seen_f.add(fl)
                    prof.facts.append(fs)
            appearances.setdefault(key, set()).add(r.conversation_id)
            if r_src:
                sources_by_key.setdefault(key, set()).add(r_src)

    for key, prof in list(by_key.items()):
        # Deterministic canonical name: longest (e.g. PostgreSQL over Postgres), then lexicographic
        sorted_names = sorted(name_candidates[key], key=lambda nm: (-len(nm), nm.lower(), nm))
        prof.name = sorted_names[0]
        prof.aliases = sorted(sorted_names[1:], key=lambda nm: (nm.lower(), nm))
        if type_candidates[key]:
            prof.type = sorted(type_candidates[key], key=lambda t: (t == "entity", t.lower(), t))[0]
        prof.facts = sorted(prof.facts, key=lambda f: (f.lower(), f))
        prof.conversation_count = len(appearances.get(key, ()))
        prof.source_conversation_ids = sorted(cid for cid in appearances.get(key, ()) if cid)
        src_set = sources_by_key.get(key, set())
        prof.source = next(iter(src_set)) if len(src_set) == 1 else ("multi" if src_set else "")
        prof.is_anchor = prof.conversation_count >= profile_threshold
        prof.id = entity_id(key)
        if key.startswith("person::ambig::"):
            scoped_entity_ids.add(prof.id)
        if prune_empty_entities and not prof.facts:
            del by_key[key]
    out.entities = sorted(by_key.values(), key=lambda p: (p.id, p.name.lower()))
    entity_ids = {p.id for p in out.entities}

    # -- relationships (with transitive near-dup ID remapping & deterministic max confidence) --
    rels: dict[tuple[str, str, str], Relationship] = {}

    def _resolve_id(nid: str) -> str:
        seen_r: set[str] = set()
        cur = nid
        while cur in id_remap and id_remap[cur] != cur and cur not in seen_r:
            seen_r.add(cur)
            cur = id_remap[cur]
        return cur

    def add(rel: Relationship) -> None:
        fid = _resolve_id(rel.from_id)
        tid = _resolve_id(rel.to_id)
        ok = (fid in kept_ids or fid in entity_ids) and (tid in kept_ids or tid in entity_ids)
        if ok and fid != tid:
            edge_key = (fid, tid, rel.type)
            prev = rels.get(edge_key)
            if prev is None:
                rels[edge_key] = Relationship(fid, tid, rel.type, rel.confidence)
            else:
                prev.confidence = max(prev.confidence, rel.confidence)

    for r in results:  # Pass 1 LLM-drawn item<->item edges
        for rel in r.relationships:
            add(rel)
    for rel in extra_relationships or []:  # Pass 2 cross-conversation edges
        add(rel)

    # deterministic item -> entity `references` using precompiled matchers + token prefilter
    show_progress = len(out.entities) >= 200
    if show_progress:
        print(
            f"  consolidating {len(out.items)} memories across {len(out.entities)} entities ...",
            file=sys.stderr,
            flush=True,
        )

    compiled_entities: list[
        tuple[EntityProfile, set[str], re.Pattern[str] | None, re.Pattern[str] | None]
    ] = []
    token_to_ent_indices: dict[str, list[int]] = {}
    always_check_indices: list[int] = []
    for ent_idx, prof in enumerate(out.entities):
        long_pat, acro_pat, idx_toks, needs_full = _compile_entity_matcher(
            [prof.name, *prof.aliases]
        )
        compiled_entities.append((prof, set(prof.source_conversation_ids), long_pat, acro_pat))
        if needs_full:
            always_check_indices.append(ent_idx)
        for tok in idx_toks:
            token_to_ent_indices.setdefault(tok, []).append(ent_idx)

    for item in out.items:
        item_text = item.content or ""
        if not item_text:
            continue
        item_low = item_text.lower()
        item_cids = set(item.source_conversation_ids or [])
        if item.source_conversation_id:
            item_cids.add(item.source_conversation_id)

        cand_indices: set[int] = set(always_check_indices)
        for tok in set(_WORD_TOK_INDEX_RE.findall(item_low)):
            hits = token_to_ent_indices.get(tok)
            if hits:
                cand_indices.update(hits)

        for ent_idx in cand_indices:
            prof, prof_cids, long_pat, acro_pat = compiled_entities[ent_idx]
            if prof.id in scoped_entity_ids and not (item_cids & prof_cids):
                continue
            if (long_pat is not None and long_pat.search(item_low)) or (
                acro_pat is not None and acro_pat.search(item_text)
            ):
                add(Relationship(item.id, prof.id, "references", 0.6))
    out.relationships = [rels[k] for k in sorted(rels)]

    # -- fuzzy candidates (review only, never auto-merge; prefiltered for >500 entities) --
    profiles = sorted(out.entities, key=lambda p: (p.name.lower(), p.id))
    names_low = [p.name.lower() for p in profiles]
    trigram_index: dict[str, list[int]] = {}
    short_indices: list[int] = []
    for idx, nl in enumerate(names_low):
        if len(nl) < 5:
            short_indices.append(idx)
        else:
            for gram in {nl[j : j + 3] for j in range(len(nl) - 2)}:
                trigram_index.setdefault(gram, []).append(idx)

    n_profiles = len(profiles)
    for i, al in enumerate(names_low):
        if show_progress and i > 0 and i % 250 == 0:
            print(
                f"  entity merge scan: {i}/{n_profiles} ...",
                file=sys.stderr,
                flush=True,
            )
        la = len(al)
        cand_js: set[int] = set()
        if la < 5:
            for j in short_indices:
                if j > i:
                    cand_js.add(j)
            # Also check slightly longer names (len 5) that can match len 4 at >= 0.86
            if la == 4:
                for gram in {al[k : k + 3] for k in range(la - 2)}:
                    for j in trigram_index.get(gram, ()):
                        if j > i:
                            cand_js.add(j)
        else:
            for gram in {al[k : k + 3] for k in range(la - 2)}:
                for j in trigram_index.get(gram, ()):
                    if j > i:
                        cand_js.add(j)
            if la == 5:
                for j in short_indices:
                    if j > i and len(names_low[j]) == 4:
                        cand_js.add(j)
        if not cand_js:
            continue
        # Reuse one SequenceMatcher per outer entity so set_seq2 / b2j / fullbcount run once.
        sm = difflib.SequenceMatcher(None, "", al)
        a = profiles[i]
        for j in sorted(cand_js):
            bl = names_low[j]
            lb = len(bl)
            # Mathematical upper bound: 2 * min(la, lb) / (la + lb) >= _FUZZY_RATIO
            if 2 * min(la, lb) < _FUZZY_RATIO * (la + lb):
                continue
            sm.set_seq1(bl)
            if sm.quick_ratio() < _FUZZY_RATIO:
                continue
            ratio = sm.ratio()
            b = profiles[j]
            if _FUZZY_RATIO <= ratio < 1.0:
                out.merge_candidates.append({"a": a.name, "b": b.name, "ratio": round(ratio, 3)})
            elif ratio == 1.0 and a.id != b.id:
                out.merge_candidates.append(
                    {
                        "a": a.name,
                        "b": b.name,
                        "a_id": a.id,
                        "b_id": b.id,
                        "ratio": 1.0,
                        "reason": "ambiguous_person_name",
                    }
                )
    if show_progress:
        print(
            f"  consolidated: {len(out.relationships)} relationships, "
            f"{len(out.merge_candidates)} fuzzy candidate(s).",
            file=sys.stderr,
            flush=True,
        )
    return out
