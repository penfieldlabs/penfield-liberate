"""ChatGPT export parser.

Ground truth (see docs/ARCHITECTURE.md):
- sharded ``conversations-*.json`` (ordered via ``export_manifest.json`` when present)
- tree in ``mapping``; walk from ``current_node`` up via ``parent`` (or latest ``create_time``
  leaf), reverse, skip null-message root
- known content_type set covers text, multimodal_text (including ``audio_transcription``
  voice transcripts and nested audio/video pointers), thoughts, reasoning_recap, code,
  execution_output, tether_browsing_display, tether_quote, sonic_webpage, system_error,
  user_editable_context (fallback Custom Instructions), model_editable_context (native_memory),
  app_pairs, computer_output, super_widget
- Canvas (``recipient`` starting with ``canmore.``) replayed into ``EmbeddedArtifact``s
- Unicode PUA citation markers (``\\ue200``..``\\ue206``) stripped from message text
- ``is_do_not_remember`` honored by default (ADR-0012); ``gizmo_id``/``gizmo_type`` preserved
- ``conversation_asset_file_names.json`` resolves ``file-service://`` and ``sediment://``
  pointers to real filenames on ``AttachmentRef``
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from ..archive import Archive, FileTooLargeError
from ..schema import markdown_code_fence
from ..util import count_words, epoch_to_iso, normalize_iso
from .base import (
    AlternateBranch,
    AttachmentRef,
    BaseParser,
    EmbeddedArtifact,
    NormalizedConversation,
    NormalizedMessage,
    apply_conflicting_dnr_exclusions,
    deduplicate_cross_shard_conversations,
    parse_dnr_flag,
)

_KNOWN_CONTENT_TYPES = frozenset(
    {
        "text",
        "multimodal_text",
        "thoughts",
        "reasoning_recap",
        "code",
        "execution_output",
        "tether_browsing_display",
        "tether_quote",
        "sonic_webpage",
        "system_error",
        "user_editable_context",
        "model_editable_context",
        "app_pairs",
        "computer_output",
        "super_widget",
    }
)
_TOOL_OUTPUT_TYPES = frozenset(
    {"execution_output", "tether_browsing_display", "tether_quote", "sonic_webpage", "system_error"}
)
_PUA_CITATION_SPAN_RE = re.compile(r"\ue200[^\ue201]*\ue201")
_PUA_STRAY_RE = re.compile(r"[\ue200-\ue206]")
_MAX_CANVAS_BYTES = 2 * 1024 * 1024  # 2 MiB hard output cap on Canvas replay
_MAX_CANVAS_PATTERN_LEN = 256
_MAX_CANVAS_QUANT_BOUND = 64
_MAX_CANVAS_UPDATES = 200


class ChatGPTParser(BaseParser):
    source = "chatgpt"

    def __init__(self, *, include_shared: bool = False, include_branches: bool = False) -> None:
        self.include_shared = include_shared
        self.include_branches = include_branches

    # -- detection ----------------------------------------------------
    @staticmethod
    def detect(zip_path: Path) -> bool:
        try:
            with Archive(zip_path) as ar:
                files = list(
                    dict.fromkeys(
                        ar.find_glob("conversations-*.json") + ar.find("conversations.json")
                    )
                )
                for f in files:
                    head = ar.peek(f)
                    if '"mapping"' in head and '"chat_messages"' not in head:
                        return True
                return False
        except Exception:
            return False

    # -- parse --------------------------------------------------------
    def parse(self, zip_path: Path) -> list[NormalizedConversation]:
        out: list[NormalizedConversation] = []
        with Archive(zip_path) as ar:
            feedback = self._load_feedback(ar)
            shared = self._load_shared(ar, include_shared=self.include_shared)
            asset_names = self._load_asset_names(ar)
            shards = self._ordered_shards(ar)

            ci_candidates: list[dict[str, Any]] = []
            mem_candidates: list[dict[str, Any]] = []

            for shard in shards:
                try:
                    for raw in ar.iter_json_array(shard):
                        if not isinstance(raw, dict):
                            continue
                        try:
                            conv = self._parse_conversation(
                                raw,
                                shard,
                                feedback,
                                shared,
                                asset_names,
                                ci_candidates=ci_candidates,
                                mem_candidates=mem_candidates,
                            )
                        except Exception as exc:  # noqa: BLE001 - degrade per record, never abort
                            out.append(self._record_error_stub(shard, exc))
                            continue
                        if conv is not None:
                            out.append(conv)
                except Exception as exc:  # noqa: BLE001 - never crash on one bad shard
                    out.append(self._error_stub(shard, exc))
                    continue

            # Fail closed on conflicting DNR before deduplicating cross-shard duplicates
            # (e.g. when both conversations.json and conversations-*.json exist).
            apply_conflicting_dnr_exclusions(out)
            out, dropped_dups = deduplicate_cross_shard_conversations(out)
            self.duplicates_dropped = dropped_dups

            out.extend(self._parse_group_chats(ar, shared, asset_names))

            ci_ordered = [
                cand
                for _, cand in sorted(
                    enumerate(ci_candidates),
                    key=lambda pair: (float(pair[1]["ts"]), pair[0]),
                    reverse=True,
                )
            ]
            mem_ordered = [
                cand
                for _, cand in sorted(
                    enumerate(mem_candidates),
                    key=lambda pair: (float(pair[1]["ts"]), pair[0]),
                    reverse=True,
                )
            ]

            ci = self._custom_instructions(ar, fallback_candidates=ci_ordered)
            if ci is not None:
                out.append(ci)

            if mem_ordered:
                best_mem = mem_ordered[0]
                out.append(
                    NormalizedConversation(
                        id="chatgpt-native-memory",
                        source="chatgpt",
                        title="ChatGPT Native Memory",
                        created_at="",
                        updated_at="",
                        kind="native_memory",
                        messages=[NormalizedMessage(role="system", content=best_mem["text"])],
                        metadata={
                            "source_file": shards[0] if shards else "conversations.json",
                            "tags": ["chatgpt-native-memory"],
                            "harvested_from_conversations": True,
                            "source_conversation_id": best_mem["conversation_id"],
                            "harvested_candidates": mem_ordered,
                        },
                    )
                )
        return out

    # -- helpers ------------------------------------------------------
    def _parse_conversation(
        self,
        raw: dict[str, Any],
        shard: str,
        feedback: dict[str, dict[str, bool]],
        shared: set[str],
        asset_names: dict[str, str] | None = None,
        *,
        ci_candidates: list[dict[str, Any]] | None = None,
        mem_candidates: list[dict[str, Any]] | None = None,
    ) -> NormalizedConversation | None:
        warnings: list[str] = []
        raw_id_primary = raw.get("id")
        raw_cid = (
            raw_id_primary
            if isinstance(raw_id_primary, str) and raw_id_primary.strip()
            else raw.get("conversation_id")
        )
        cid_hint = str(raw_cid).strip() if isinstance(raw_cid, str) and raw_cid.strip() else ""
        is_dnr, is_ambig_dnr = parse_dnr_flag(raw)
        is_shared_conv = bool(cid_hint and cid_hint in shared) or bool(raw.get("is_shared"))
        allow_context_harvest = not is_dnr and not is_shared_conv
        conv_fallback_ts = _coerce_epoch(raw.get("update_time")) or _coerce_epoch(
            raw.get("create_time")
        )

        raw_mapping = raw.get("mapping")
        mapping_corrupt = raw_mapping is not None and not isinstance(raw_mapping, dict)
        mapping = raw_mapping if isinstance(raw_mapping, dict) else {}
        raw_current_node = raw.get("current_node")
        missing_current_node = (
            isinstance(raw_current_node, str)
            and bool(raw_current_node.strip())
            and raw_current_node not in mapping
        )
        thread, active_node_ids = self._active_thread_with_ids(mapping, raw_current_node)

        messages: list[NormalizedMessage] = []
        attachments: list[AttachmentRef] = []
        artifacts: list[EmbeddedArtifact] = []
        canvas_state: dict[str, EmbeddedArtifact] = {}
        last_canvas_key: str | None = None
        models: Counter[str] = Counter()
        has_reasoning = False
        has_media = False
        resolved_names = asset_names or {}
        local_ci_hits: list[tuple[float, str]] = []
        local_mem_hits: list[tuple[float, str]] = []

        for idx, node in enumerate(thread):
            msg = node.get("message")
            if not isinstance(msg, dict):
                continue
            author = msg.get("author") or {}
            role = author.get("role") if isinstance(author, dict) else None
            if role not in ("user", "assistant", "system", "tool"):
                continue

            content = msg.get("content") or {}
            ct = content.get("content_type") if isinstance(content, dict) else None
            raw_md = msg.get("metadata")
            md: dict[str, Any] = raw_md if isinstance(raw_md, dict) else {}
            recipient = msg.get("recipient")
            recipient_s = recipient.strip() if isinstance(recipient, str) else ""

            # 1. Harvest Tier-0 custom instructions & native memory ONLY from non-DNR,
            # non-shared conversations (ADR-0012), retaining source conversation provenance!
            msg_dnr = parse_dnr_flag(msg)[0] or parse_dnr_flag(content)[0] or parse_dnr_flag(md)[0]
            if ct == "user_editable_context" and isinstance(content, dict):
                if allow_context_harvest and not msg_dnr and ci_candidates is not None:
                    ci_block = _format_user_editable_context(content)
                    if ci_block:
                        eff_ts = _coerce_epoch(msg.get("create_time")) or conv_fallback_ts
                        local_ci_hits.append((eff_ts, ci_block))
                continue
            if ct == "model_editable_context" and isinstance(content, dict):
                if allow_context_harvest and not msg_dnr and mem_candidates is not None:
                    mem_val = content.get("model_set_context")
                    if isinstance(mem_val, str) and mem_val.strip():
                        eff_ts = _coerce_epoch(msg.get("create_time")) or conv_fallback_ts
                        local_mem_hits.append((eff_ts, mem_val.strip()))
                continue

            # 2. Replay Canvas (recipient="canmore.*") into EmbeddedArtifacts BEFORE tool filtering!
            if recipient_s.startswith("canmore."):
                last_canvas_key = _replay_canvas(
                    recipient_s,
                    content,
                    idx,
                    artifacts,
                    canvas_state,
                    last_canvas_key,
                    warnings,
                )
                continue

            # 3. Filter visually hidden, weight == 0, and internal tool-routing turns cleanly.
            if md.get("is_visually_hidden_from_conversation") is True:
                continue
            weight = msg.get("weight")
            if (
                weight is not None
                and not isinstance(weight, bool)
                and isinstance(weight, (int, float))
                and float(weight) == 0.0
            ):
                continue
            if role == "system":
                continue
            if role == "assistant" and recipient_s and recipient_s != "all":
                # Internal tool invocation (browser, web, python, dalle.text2im, bio, etc.)
                continue
            if role == "tool" and ct not in _TOOL_OUTPUT_TYPES:
                continue

            text, is_reasoning, media, drift = _extract_content(content)
            text = _strip_pua_citations(text)
            if drift:
                warnings.append(f"FORMAT_DRIFT content_type={ct!r}")
            has_reasoning = has_reasoning or is_reasoning
            model = md.get("model_slug")
            if isinstance(model, str) and model and role == "assistant":
                models[model] += 1
            msg_idx = len(messages)
            for att in _attachments(md, msg_idx, resolved_names):
                attachments.append(att)
            if media:
                has_media = True
                for m in media:
                    ptrs = _extract_asset_pointers(m)
                    m_ftype = (
                        m.get("content_type") if isinstance(m.get("content_type"), str) else None
                    )
                    if not ptrs:
                        attachments.append(
                            AttachmentRef(
                                filename="asset",
                                file_type=m_ftype,
                                original_path=None,
                                source_message_index=msg_idx,
                            )
                        )
                    else:
                        for ptr in ptrs:
                            fname = _resolve_asset_filename(ptr, resolved_names)
                            attachments.append(
                                AttachmentRef(
                                    filename=fname,
                                    file_type=m_ftype,
                                    original_path=ptr,
                                    source_message_index=msg_idx,
                                )
                            )
            if not text.strip() and not media:
                continue
            messages.append(
                NormalizedMessage(
                    role=role,
                    content=text,
                    timestamp=epoch_to_iso(msg.get("create_time")),
                    model=model if isinstance(model, str) else None,
                    is_reasoning=is_reasoning,
                )
            )

        title = str(raw.get("title") or "Untitled")
        first_body = (
            messages[0].content if messages else (artifacts[0].content if artifacts else "")
        )
        cid = (
            str(raw_cid).strip()
            if isinstance(raw_cid, str) and raw_cid.strip()
            else _anon_cg_id(title, first_body)
        )
        if allow_context_harvest:
            if ci_candidates is not None:
                for eff_ts, ci_block in local_ci_hits:
                    ci_candidates.append({"ts": eff_ts, "conversation_id": cid, "text": ci_block})
            if mem_candidates is not None:
                for eff_ts, mem_txt in local_mem_hits:
                    mem_candidates.append({"ts": eff_ts, "conversation_id": cid, "text": mem_txt})

        if not messages and not artifacts:
            if is_dnr and cid_hint:
                pass
            elif mapping_corrupt or missing_current_node or _mapping_has_visible_messages(mapping):
                return self._record_error_stub(shard, ValueError("unrecoverable conversation tree"))
            else:
                return None
        user_words = sum(count_words(m.content) for m in messages if m.role == "user")
        asst_words = sum(count_words(m.content) for m in messages if m.role == "assistant")

        tags: list[str] = []
        if is_shared_conv:
            tags.append("shared-public")
        gizmo_id = raw.get("gizmo_id")
        gizmo_type = raw.get("gizmo_type")
        meta: dict[str, Any] = {
            "source_file": shard,
            "parse_warnings": warnings,
            "has_reasoning": has_reasoning,
            "has_media": has_media,
            "has_artifacts": bool(artifacts),
            "is_archived": bool(raw.get("is_archived")),
            "is_starred": bool(raw.get("is_starred")),
            "feedback": feedback.get(cid, {}),
            "shared": is_shared_conv,
            "tags": tags,
        }
        if isinstance(gizmo_id, str) and gizmo_id.strip():
            meta["gizmo_id"] = gizmo_id.strip()
        if isinstance(gizmo_type, str) and gizmo_type.strip():
            meta["gizmo_type"] = gizmo_type.strip()
            if gizmo_type.strip() == "snorlax":
                tags.append("chatgpt-project")
                if isinstance(gizmo_id, str) and gizmo_id.strip():
                    meta["chatgpt_project_id"] = gizmo_id.strip()

        if is_ambig_dnr:
            meta["ambiguous_dnr"] = True

        omitted_endpoints, omitted_msgs, alt_branches = self._extract_off_main_branches(
            mapping,
            active_node_ids,
            collect_branches=self.include_branches,
        )
        if omitted_endpoints or omitted_msgs:
            meta["omitted_branch_endpoints"] = omitted_endpoints
            meta["omitted_branch_messages"] = omitted_msgs
            if self.include_branches:
                meta["branches_included"] = True

        return NormalizedConversation(
            id=cid,
            source="chatgpt",
            title=title,
            created_at=epoch_to_iso(raw.get("create_time")) or "",
            updated_at=epoch_to_iso(raw.get("update_time")) or "",
            messages=messages,
            model=(models.most_common(1)[0][0] if models else raw.get("default_model_slug")),
            message_count=len(messages),
            user_word_count=user_words,
            assistant_word_count=asst_words,
            artifacts=artifacts,
            attachments=attachments,
            alternate_branches=alt_branches,
            omitted_branch_endpoints=omitted_endpoints,
            omitted_branch_messages=omitted_msgs,
            do_not_remember=is_dnr,
            metadata=meta,
        )

    @staticmethod
    def _ordered_shards(ar: Archive) -> list[str]:
        """Honor ``export_manifest.json`` shard ordering when present, reading both
        ``conversations.json`` and ``conversations-*.json`` if both exist."""
        sharded = ar.find_glob("conversations-*.json")
        unsharded = ar.find("conversations.json")
        discovered = list(dict.fromkeys(sharded + unsharded))
        if len(discovered) <= 1:
            return discovered
        manifest_files = ar.find("export_manifest.json")
        if not manifest_files:
            return discovered

        by_basename: dict[str, list[str]] = {}
        for p in discovered:
            by_basename.setdefault(p.rsplit("/", 1)[-1], []).append(p)
        by_exact = set(discovered)

        ordered: list[str] = []
        seen: set[str] = set()

        def _extract_names(obj: Any) -> list[str]:
            found: list[str] = []
            if isinstance(obj, str):
                if "conversations" in obj and obj.endswith(".json"):
                    found.append(obj.replace("\\", "/").lstrip("/"))
            elif isinstance(obj, list):
                for item in obj:
                    found.extend(_extract_names(item))
            elif isinstance(obj, dict):
                for v in obj.values():
                    found.extend(_extract_names(v))
            return found

        for mname in manifest_files:
            try:
                mdata = ar.read_json(mname)
            except Exception:  # noqa: BLE001
                continue
            for ref in _extract_names(mdata):
                if ref in by_exact and ref not in seen:
                    ordered.append(ref)
                    seen.add(ref)
                else:
                    base = ref.rsplit("/", 1)[-1]
                    for cand in by_basename.get(base, ()):
                        if cand not in seen:
                            ordered.append(cand)
                            seen.add(cand)
        for p in discovered:
            if p not in seen:
                ordered.append(p)
                seen.add(p)
        return ordered

    @staticmethod
    def _load_asset_names(ar: Archive) -> dict[str, str]:
        """Load ``conversation_asset_file_names.json`` pointer -> filename map."""
        out: dict[str, str] = {}
        for name in ar.find("conversation_asset_file_names.json"):
            try:
                data = ar.read_json(name)
            except Exception:  # noqa: BLE001
                continue
            if isinstance(data, dict):
                for k, v in data.items():
                    if isinstance(k, str) and isinstance(v, str) and v.strip():
                        out[k] = v.strip()
        return out

    @staticmethod
    def _active_thread_with_ids(mapping: dict, current_node) -> tuple[list[dict], set[str]]:
        """Walk current_node -> root via parent, falling back to _guess_leaf when missing."""
        chain: list[dict] = []
        seen: set[str] = set()
        if isinstance(current_node, str) and current_node in mapping:
            nid: str | None = current_node
        else:
            nid = _guess_leaf(mapping)
        while nid and nid not in seen:
            seen.add(nid)
            node = mapping.get(nid)
            if not isinstance(node, dict):
                break
            chain.append(node)
            nid = node.get("parent")
        chain.reverse()
        return chain, seen

    @staticmethod
    def _active_thread(mapping: dict, current_node) -> list[dict]:
        chain, _ = ChatGPTParser._active_thread_with_ids(mapping, current_node)
        return chain

    @staticmethod
    def _extract_off_main_branches(
        mapping: dict,
        active_node_ids: set[str],
        *,
        collect_branches: bool = False,
    ) -> tuple[int, int, list[AlternateBranch]]:
        """Count omitted conversational branch endpoints & messages (excluding tool/system nodes).

        When *collect_branches* is True, also reconstruct each alternate branch from its
        divergence point to its endpoint in chronological order.
        """
        if not mapping:
            return 0, 0, []

        off_msgs: dict[str, tuple[NormalizedMessage, float]] = {}
        for nid, node in mapping.items():
            if not isinstance(nid, str) or nid in active_node_ids or not isinstance(node, dict):
                continue
            msg = node.get("message")
            if not isinstance(msg, dict):
                continue
            author = msg.get("author") or {}
            role = author.get("role") if isinstance(author, dict) else None
            # Never count tool or system nodes as conversational branches.
            if role not in ("user", "assistant"):
                continue
            md = msg.get("metadata") or {}
            if not isinstance(md, dict):
                md = {}
            if md.get("is_visually_hidden_from_conversation") is True:
                continue
            weight = msg.get("weight")
            if (
                weight is not None
                and not isinstance(weight, bool)
                and isinstance(weight, (int, float))
                and float(weight) == 0.0
            ):
                continue
            recipient = msg.get("recipient")
            recipient_s = recipient.strip() if isinstance(recipient, str) else ""
            if role == "assistant" and recipient_s and recipient_s != "all":
                continue
            content = msg.get("content") or {}
            if not isinstance(content, dict):
                continue
            ct = content.get("content_type", "")
            if ct in ("user_editable_context", "model_editable_context"):
                continue
            text, is_reasoning, _media, _drift = _extract_content(content)
            text = _strip_pua_citations(text)
            if not text.strip():
                continue
            model = md.get("model_slug")
            ts_epoch = _coerce_epoch(msg.get("create_time"))
            off_msgs[nid] = (
                NormalizedMessage(
                    role=role,
                    content=text,
                    timestamp=epoch_to_iso(msg.get("create_time")),
                    model=model if isinstance(model, str) else None,
                    is_reasoning=is_reasoning,
                ),
                ts_epoch,
            )

        if not off_msgs:
            return 0, 0, []

        # Walk parent chains skipping intermediate tool/system nodes to find conversational parents.
        has_off_conv_child: set[str] = set()
        for nid in off_msgs:
            seen_walk: set[str] = {nid}
            cur = mapping.get(nid, {}).get("parent") if isinstance(mapping.get(nid), dict) else None
            while isinstance(cur, str) and cur and cur not in seen_walk:
                seen_walk.add(cur)
                if cur in active_node_ids:
                    break
                if cur in off_msgs:
                    has_off_conv_child.add(cur)
                    break
                pnode = mapping.get(cur)
                cur = pnode.get("parent") if isinstance(pnode, dict) else None

        endpoints = sorted(
            (nid for nid in off_msgs if nid not in has_off_conv_child),
            key=lambda x: (off_msgs[x][1], x),
        )
        n_endpoints = len(endpoints)
        n_messages = len(off_msgs)
        if not collect_branches:
            return n_endpoints, n_messages, []

        branches: list[AlternateBranch] = []
        for idx_b, ep in enumerate(endpoints, 1):
            chain_msgs: list[NormalizedMessage] = []
            seen_walk = set()
            cur_b: str | None = ep
            while isinstance(cur_b, str) and cur_b and cur_b not in seen_walk:
                seen_walk.add(cur_b)
                if cur_b in active_node_ids:
                    break
                if cur_b in off_msgs:
                    chain_msgs.append(off_msgs[cur_b][0])
                pnode = mapping.get(cur_b)
                cur_b = pnode.get("parent") if isinstance(pnode, dict) else None
            chain_msgs.reverse()
            if chain_msgs:
                branches.append(AlternateBranch(messages=chain_msgs, branch_index=idx_b))
        return n_endpoints, n_messages, branches

    @staticmethod
    def _load_feedback(ar: Archive) -> dict:
        out: dict[str, dict] = {}
        for name in ar.find("message_feedback.json"):
            try:
                items = ar.read_json(name)
            except Exception:  # noqa: BLE001
                continue
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                cid = item.get("conversation_id")
                if isinstance(cid, str) and cid:
                    out.setdefault(cid, {})[str(item.get("id", ""))] = item.get("rating")

        def _is(rating, word):
            return rating is not None and word in str(rating).lower()

        return {
            cid: {
                "thumbs_up": any(_is(r, "up") for r in v.values()),
                "thumbs_down": any(_is(r, "down") for r in v.values()),
            }
            for cid, v in out.items()
        }

    @staticmethod
    def _load_shared(ar: Archive, *, include_shared: bool = False) -> set[str]:
        """conversation_ids that were publicly shared (shared_conversations.json).

        Fails closed if ``shared_conversations.json`` exists but cannot be parsed
        unless *include_shared* is explicitly True.
        """
        out: set[str] = set()
        for name in ar.find("shared_conversations.json"):
            try:
                items = ar.read_json(name)
            except Exception as exc:  # noqa: BLE001
                if include_shared:
                    continue
                raise ValueError(
                    f"Cannot read {name} to exclude shared conversations ({type(exc).__name__}). "
                    "Fix the export file or re-run with --include-shared to include shared chats."
                ) from exc
            if not isinstance(items, list):
                if include_shared:
                    continue
                raise ValueError(
                    f"Malformed {name} (expected JSON list) — refusing to export shared "
                    "conversations fail-open. Re-run with --include-shared to include shared chats."
                )
            for item in items:
                if not isinstance(item, dict):
                    if include_shared:
                        continue
                    raise ValueError(
                        f"Malformed entry in {name} — refusing to export shared conversations "
                        "fail-open. Re-run with --include-shared to include shared chats."
                    )
                cid = item.get("conversation_id")
                if not isinstance(cid, str) or not cid.strip():
                    if include_shared:
                        continue
                    raise ValueError(
                        f"Malformed entry in {name} (missing conversation_id) — refusing to "
                        "export shared conversations fail-open. Re-run with --include-shared "
                        "to include shared chats."
                    )
                out.add(cid.strip())
        return out

    @staticmethod
    def _parse_group_chats(
        ar: Archive, shared: set[str], asset_names: dict[str, str] | None = None
    ) -> list[NormalizedConversation]:
        """Parse OpenAI group_chats.json (either ``{"chats": [...]}`` or bare list)."""
        out: list[NormalizedConversation] = []
        resolved_names = asset_names or {}
        for name in ar.find("group_chats.json"):
            try:
                data = ar.read_json(name)
            except Exception as exc:  # noqa: BLE001
                out.append(ChatGPTParser._error_stub(name, exc))
                continue
            chats = data.get("chats") if isinstance(data, dict) else data
            if not isinstance(chats, list):
                continue
            for raw in chats:
                if not isinstance(raw, dict):
                    continue
                try:
                    raw_cid = raw.get("id")
                    raw_msgs = raw.get("messages")
                    if not isinstance(raw_msgs, list):
                        continue
                    messages: list[NormalizedMessage] = []
                    attachments: list[AttachmentRef] = []
                    for idx, m in enumerate(raw_msgs):
                        if not isinstance(m, dict):
                            continue
                        raw_role = str(m.get("role") or "user").lower()
                        role = (
                            raw_role
                            if raw_role in ("user", "assistant", "system", "tool")
                            else "user"
                        )
                        text = m.get("text")
                        if not isinstance(text, str) or not text.strip():
                            c = m.get("content")
                            if isinstance(c, str):
                                text = c
                            elif isinstance(c, dict):
                                text, _, _, _ = _extract_content(c)
                            else:
                                text = ""
                        text = _strip_pua_citations(text) if isinstance(text, str) else ""
                        for att in m.get("attachments") or []:
                            if not isinstance(att, dict):
                                continue
                            ptr = att.get("id") or att.get("asset_pointer") or att.get("file_id")
                            ptr_s = str(ptr) if isinstance(ptr, str) and ptr else None
                            raw_fname = att.get("name") or att.get("filename")
                            fname = (
                                str(raw_fname).strip()
                                if isinstance(raw_fname, str) and raw_fname.strip()
                                else (
                                    _resolve_asset_filename(ptr_s, resolved_names)
                                    if ptr_s
                                    else "attachment"
                                )
                            )
                            ftype = att.get("mime_type") or att.get("mimeType") or att.get("type")
                            attachments.append(
                                AttachmentRef(
                                    filename=fname,
                                    file_type=ftype if isinstance(ftype, str) else None,
                                    original_path=ptr_s,
                                    source_message_index=idx,
                                )
                            )
                        if not text.strip():
                            continue
                        ts = (
                            normalize_iso(m.get("created_at"))
                            if isinstance(m.get("created_at"), str)
                            else epoch_to_iso(m.get("create_time"))
                        )
                        messages.append(NormalizedMessage(role=role, content=text, timestamp=ts))
                    gc_dnr, gc_ambig = parse_dnr_flag(raw)
                    if not messages:
                        if not gc_dnr or not (isinstance(raw_cid, str) and raw_cid.strip()):
                            continue
                    title = str(raw.get("name") or raw.get("title") or "Untitled Group Chat")
                    cid = (
                        str(raw_cid).strip()
                        if isinstance(raw_cid, str) and raw_cid.strip()
                        else _anon_cg_id(title, messages[0].content if messages else "")
                    )
                    created = (
                        normalize_iso(raw.get("created_at"))
                        if isinstance(raw.get("created_at"), str)
                        else epoch_to_iso(raw.get("create_time"))
                    ) or ""
                    updated = (
                        normalize_iso(raw.get("updated_at"))
                        if isinstance(raw.get("updated_at"), str)
                        else epoch_to_iso(raw.get("update_time"))
                    ) or ""
                    is_shared = cid in shared or bool(raw.get("is_shared"))
                    tags = ["group-chat"] + (["shared-public"] if is_shared else [])
                    meta: dict[str, Any] = {
                        "source_file": name,
                        "group_chat": True,
                        "shared": is_shared,
                        "parse_warnings": [],
                        "tags": tags,
                    }
                    for wkey in ("workspace_id", "workspace_name", "gizmo_id", "gizmo_type"):
                        wval = raw.get(wkey)
                        if isinstance(wval, str) and wval.strip():
                            meta[wkey] = wval.strip()
                    if isinstance(raw.get("participants"), list):
                        meta["participant_count"] = len(raw["participants"])
                    if gc_ambig:
                        meta["ambiguous_dnr"] = True
                    out.append(
                        NormalizedConversation(
                            id=cid,
                            source="chatgpt",
                            title=title,
                            created_at=created,
                            updated_at=updated,
                            messages=messages,
                            message_count=len(messages),
                            user_word_count=sum(
                                count_words(x.content) for x in messages if x.role == "user"
                            ),
                            assistant_word_count=sum(
                                count_words(x.content) for x in messages if x.role == "assistant"
                            ),
                            attachments=attachments,
                            do_not_remember=gc_dnr,
                            is_group_chat=True,
                            metadata=meta,
                        )
                    )
                except Exception as exc:  # noqa: BLE001
                    out.append(ChatGPTParser._record_error_stub(name, exc))
        return out

    @staticmethod
    def _custom_instructions(
        ar: Archive,
        *,
        fallback_parts: list[str] | None = None,
        fallback_candidates: list[dict[str, Any]] | None = None,
    ) -> NormalizedConversation | None:
        files = ar.find("user_settings.json")
        parts: list[str] = []
        for fname in files:
            try:
                data = ar.read_json(fname)
            except Exception:  # noqa: BLE001
                continue
            entries = data if isinstance(data, list) else [data]
            for settings in entries:
                text = _find_custom_instructions(settings)
                if text and text not in parts:
                    parts.append(text)
        harvested_meta: dict[str, Any] = {}
        if not parts:
            if fallback_candidates:
                best = fallback_candidates[0]
                if best.get("text"):
                    parts.append(str(best["text"]))
                    harvested_meta = {
                        "harvested_from_conversations": True,
                        "source_conversation_id": str(best.get("conversation_id") or ""),
                        "harvested_candidates": list(fallback_candidates),
                    }
            elif fallback_parts:
                for fb in fallback_parts:
                    if fb and fb not in parts:
                        parts.append(fb)
        if not parts:
            return None
        meta: dict[str, Any] = {"source_file": files[0] if files else "conversations.json"}
        meta.update(harvested_meta)
        return NormalizedConversation(
            id="chatgpt-custom-instructions",
            source="chatgpt",
            title="ChatGPT Custom Instructions",
            created_at="",
            updated_at="",
            kind="custom_instructions",
            messages=[NormalizedMessage(role="system", content="\n\n".join(parts))],
            metadata=meta,
        )

    @staticmethod
    def _error_stub(shard, exc) -> NormalizedConversation:
        err_kind = "too_large" if isinstance(exc, FileTooLargeError) else "corrupt"
        return NormalizedConversation(
            id=f"parse-error::{shard}",
            source="chatgpt",
            title="(unparseable shard)",
            created_at="",
            updated_at="",
            metadata={
                "source_file": shard,
                "shard_error_kind": err_kind,
                "shard_error_detail": type(exc).__name__,
                "parse_warnings": [f"shard parse error ({err_kind}): {exc}"],
            },
        )

    @staticmethod
    def _record_error_stub(shard, exc) -> NormalizedConversation:
        return NormalizedConversation(
            id=f"record-parse-error::{shard}",
            source="chatgpt",
            title="(unparseable record)",
            created_at="",
            updated_at="",
            metadata={
                "source_file": shard,
                "parse_warnings": [f"record parse error: {type(exc).__name__}"],
            },
        )


# -- module-level content helpers -------------------------------------
def _anon_cg_id(title: str, first_body: str) -> str:
    digest = hashlib.sha256(f"chatgpt|{title}|{first_body[:500]}".encode()).hexdigest()[:16]
    return f"chatgpt-anon-{digest}"


def _strip_pua_citations(text: str) -> str:
    if not text:
        return text
    cleaned = _PUA_CITATION_SPAN_RE.sub("", text)
    return _PUA_STRAY_RE.sub("", cleaned)


def _format_user_editable_context(content: dict[str, Any]) -> str:
    chunks: list[str] = []
    up = content.get("user_profile")
    ui = content.get("user_instructions")
    if isinstance(up, str) and up.strip():
        chunks.append(f"user_profile: {up.strip()}")
    if isinstance(ui, str) and ui.strip():
        chunks.append(f"user_instructions: {ui.strip()}")
    return "\n\n".join(chunks)


def _coerce_epoch(val: Any) -> float:
    if val is None or isinstance(val, bool):
        return 0.0
    try:
        return float(val)
    except (TypeError, ValueError):
        return 0.0


def _is_safe_canvas_regex(pat: str) -> bool:
    """Strict structural check preventing O(n^2)/O(n^3) ReDoS in Canvas regex patterns.

    Rejects:
    - Patterns > 256 chars or empty
    - Backreferences (``\\1``..``\\9``) and ``(?...)`` group extensions / lookarounds
    - Any quantified group ``(...)`` or quantifier/alternation inside a group
    - ALL unbounded quantifiers (``*``, ``+``, ``{m,}``) — closes O(n^2) unanchored scans
      like ``[a-z]*Z``, ``[^x]*Z``, ``a*Z``, ``.*Z`` on 2 MiB docs
    - More than 1 bounded quantifier (``?`` or ``{m,n}`` with ASCII digits and upper bound <= 64)
    - Any top-level alternation ``|`` combined with a quantifier
    """
    if not pat or len(pat) > _MAX_CANVAS_PATTERN_LEN:
        return False
    in_class = False
    group_depth = 0
    quant_count = 0
    has_alternation = False
    prev_was_quant = False
    prev_was_group_close = False
    i = 0
    n = len(pat)
    while i < n:
        ch = pat[i]
        if ch == "\\":
            if i + 1 >= n:
                return False
            nxt = pat[i + 1]
            if not in_class and nxt.isascii() and nxt.isdigit() and nxt != "0":
                return False  # backreference
            prev_was_quant = False
            prev_was_group_close = False
            i += 2
            continue
        if in_class:
            if ch == "]":
                in_class = False
            i += 1
            continue
        if ch == "[":
            in_class = True
            prev_was_quant = False
            prev_was_group_close = False
            i += 1
            continue
        if ch == "(":
            if i + 1 < n and pat[i + 1] == "?":
                return False  # lookarounds / inline flags / extensions
            group_depth += 1
            prev_was_quant = False
            prev_was_group_close = False
            i += 1
            continue
        if ch == ")":
            if group_depth <= 0:
                return False
            group_depth -= 1
            prev_was_quant = False
            prev_was_group_close = True
            i += 1
            continue
        if ch == "|":
            if group_depth > 0:
                return False  # alternation inside group
            has_alternation = True
            prev_was_quant = False
            prev_was_group_close = False
            i += 1
            continue
        if ch in ("*", "+"):
            return False  # reject ALL unbounded quantifiers (* and +)
        if ch in ("?", "{"):
            if prev_was_quant or prev_was_group_close or group_depth > 0:
                return False  # stacked quantifier, quantified group, or quantifier inside group
            quant_count += 1
            if quant_count > 1:
                return False
            if ch == "{":
                close = pat.find("}", i + 1)
                if close == -1:
                    return False
                inner = pat[i + 1 : close]
                if "," in inner:
                    lo_s, hi_s = inner.split(",", 1)
                    if not (
                        lo_s.isascii() and lo_s.isdigit() and hi_s.isascii() and hi_s.isdigit()
                    ):
                        return False  # reject unbounded {m,}, Unicode superscripts, non-digits
                    try:
                        lo_v, hi_v = int(lo_s), int(hi_s)
                    except ValueError:
                        return False
                    if hi_v < lo_v or hi_v > _MAX_CANVAS_QUANT_BOUND:
                        return False
                else:
                    if not (inner.isascii() and inner.isdigit()):
                        return False
                    try:
                        bound_v = int(inner)
                    except ValueError:
                        return False
                    if bound_v > _MAX_CANVAS_QUANT_BOUND:
                        return False
                i = close + 1
            else:
                i += 1
            prev_was_quant = True
            prev_was_group_close = False
            continue
        prev_was_quant = False
        prev_was_group_close = False
        i += 1
    if has_alternation and quant_count > 0:
        return False
    return (not in_class) and group_depth == 0


_WHOLE_DOC_CANVAS_PATTERNS: frozenset[str] = frozenset(
    {
        ".*",
        "^.*$",
        "^.*",
        ".*$",
        ".+",
        "^.+$",
        "^.+",
        ".+$",
        r"[\s\S]*",
        r"^[\s\S]*$",
        r"[\s\S]+",
        r"^[\s\S]+$",
        r"[\w\W]*",
        r"^[\w\W]*$",
        r"[\d\D]*",
        r"^[\d\D]*$",
        r"(?:.|\n)*",
        r"^(?:.|\n)*$",
        r"(?:.|\r|\n)*",
        r"^(?:.|\r|\n)*$",
        r"(.|\n)*",
        r"^(.|\n)*$",
    }
)
_INLINE_FLAG_PREFIX_RE = re.compile(r"^\(\?[imsx]+\)")


def _is_whole_doc_canvas_pattern(pat: str) -> bool:
    """Return True when *pat* is a standard whole-document replace idiom (no regex needed)."""
    core = _INLINE_FLAG_PREFIX_RE.sub("", pat.strip())
    return core in _WHOLE_DOC_CANVAS_PATTERNS


def _bounded_canvas_replace(
    doc: str, pat: str, rep: str, *, multiple: bool
) -> tuple[str | None, str | None]:
    """Apply whole-doc or safe regex replacement with pre-allocation size check.

    Never applies a rejected regex pattern as literal text by guessing.
    Returns ``(new_doc, warning_code)``.
    """
    base_bytes = len(doc.encode("utf-8"))
    rep_bytes = len(rep.encode("utf-8"))
    if rep_bytes > _MAX_CANVAS_BYTES:
        return None, "canvas_update_skipped_size_limit"
    if _is_whole_doc_canvas_pattern(pat):
        return rep, None
    if not _is_safe_canvas_regex(pat):
        return None, "canvas_update_skipped_unsafe_pattern"

    try:
        compiled = re.compile(pat)
    except re.error:
        return None, "canvas_update_skipped_unsafe_pattern"

    spans: list[tuple[int, int]] = []
    proj_bytes = base_bytes
    for m in compiled.finditer(doc):
        proj_bytes += rep_bytes - len(m.group(0).encode("utf-8"))
        if proj_bytes > _MAX_CANVAS_BYTES:
            return None, "canvas_update_skipped_size_limit"
        spans.append((m.start(), m.end()))
        if not multiple:
            break
    if not spans:
        return doc, None
    pieces: list[str] = []
    pos = 0
    for start, end in spans:
        pieces.append(doc[pos:start])
        pieces.append(rep)
        pos = end
    pieces.append(doc[pos:])
    return "".join(pieces), None


def _replay_canvas(
    recipient: str,
    content: object,
    idx: int,
    artifacts: list[EmbeddedArtifact],
    canvas_state: dict[str, EmbeddedArtifact],
    last_canvas_key: str | None,
    warnings: list[str] | None = None,
) -> str | None:
    """Replay ``canmore.create_textdoc`` / ``canmore.update_textdoc`` safely into artifacts."""
    action = recipient.split(".", 1)[-1].lower()
    if action not in ("create_textdoc", "update_textdoc"):
        return last_canvas_key

    def _warn(code: str) -> None:
        if warnings is not None:
            warnings.append(code)

    def _handle_malformed_update(raw_hint: str | None) -> str | None:
        if isinstance(raw_hint, str):
            m = re.search(r'"(?:name|title)"\s*:\s*"([^"]+)"', raw_hint)
            if m:
                hint_key = m.group(1).strip()
                if hint_key:
                    art_hint = canvas_state.get(hint_key)
                    if art_hint is not None:
                        art_hint.incomplete = True
                        art_hint.skipped_updates += 1
                        _warn("canvas_update_malformed_payload")
                    else:
                        _warn("canvas_update_unresolved_target")
                    return last_canvas_key
        art_fallback = canvas_state.get(last_canvas_key) if last_canvas_key else None
        if art_fallback is not None:
            art_fallback.incomplete = True
            art_fallback.skipped_updates += 1
        _warn("canvas_update_malformed_payload")
        return last_canvas_key

    if not isinstance(content, dict):
        if action == "create_textdoc":
            _warn("canvas_create_malformed_payload")
            return last_canvas_key
        return _handle_malformed_update(None)

    raw_text = content.get("text")
    if not isinstance(raw_text, str) or not raw_text.strip():
        if action == "create_textdoc":
            _warn("canvas_create_malformed_payload")
            return last_canvas_key
        return _handle_malformed_update(raw_text if isinstance(raw_text, str) else None)

    try:
        payload = json.loads(raw_text)
    except Exception:  # noqa: BLE001
        if action == "create_textdoc":
            _warn("canvas_create_malformed_payload")
            return last_canvas_key
        return _handle_malformed_update(raw_text)

    if not isinstance(payload, dict):
        if action == "create_textdoc":
            _warn("canvas_create_malformed_payload")
            return last_canvas_key
        return _handle_malformed_update(raw_text)

    if action == "create_textdoc":
        doc_name = str(payload.get("name") or payload.get("title") or "Canvas Document").strip()
        doc_type = payload.get("type")
        doc_body = payload.get("content")
        if not isinstance(doc_body, str) or not doc_body:
            _warn("canvas_create_malformed_payload")
            return last_canvas_key
        truncated_create = False
        if len(doc_body.encode("utf-8")) > _MAX_CANVAS_BYTES:
            _warn("canvas_create_truncated_size_limit")
            doc_body = doc_body.encode("utf-8")[:_MAX_CANVAS_BYTES].decode("utf-8", "ignore")
            truncated_create = True
        art = EmbeddedArtifact(
            title=doc_name,
            content=doc_body,
            source_message_index=idx,
            tool=recipient,
            media_type=doc_type if isinstance(doc_type, str) and doc_type else None,
            incomplete=truncated_create,
            skipped_updates=1 if truncated_create else 0,
        )
        artifacts.append(art)
        canvas_state[doc_name] = art
        return doc_name

    # action == "update_textdoc"
    raw_target = payload.get("name") or payload.get("title")
    target_key = raw_target.strip() if isinstance(raw_target, str) and raw_target.strip() else ""
    if target_key:
        art_target = canvas_state.get(target_key)
        if art_target is None:
            _warn("canvas_update_unresolved_target")
            return last_canvas_key
    else:
        art_target = canvas_state.get(last_canvas_key) if last_canvas_key else None
        if art_target is None:
            _warn("canvas_update_unresolved_target")
            return last_canvas_key

    if isinstance(payload.get("content"), str) and payload["content"]:
        new_body = payload["content"]
        if len(new_body.encode("utf-8")) > _MAX_CANVAS_BYTES:
            _warn("canvas_update_skipped_size_limit")
            art_target.incomplete = True
            art_target.skipped_updates += 1
            return art_target.title
        art_target.content = new_body
        return art_target.title

    if "updates" not in payload:
        art_target.incomplete = True
        art_target.skipped_updates += 1
        _warn("canvas_update_malformed_payload")
        return art_target.title

    updates = payload.get("updates")
    if not isinstance(updates, list):
        art_target.incomplete = True
        art_target.skipped_updates += 1
        _warn("canvas_update_malformed_payload")
        return art_target.title

    if len(updates) > _MAX_CANVAS_UPDATES:
        _warn("canvas_update_truncated_batch")
        art_target.incomplete = True
        art_target.skipped_updates += len(updates) - _MAX_CANVAS_UPDATES

    for upd in updates[:_MAX_CANVAS_UPDATES]:
        if not isinstance(upd, dict):
            _warn("canvas_update_invalid_entry")
            art_target.incomplete = True
            art_target.skipped_updates += 1
            continue
        pat = upd.get("pattern")
        rep = upd.get("replacement")
        if not isinstance(pat, str) or not isinstance(rep, str):
            _warn("canvas_update_invalid_entry")
            art_target.incomplete = True
            art_target.skipped_updates += 1
            continue
        multiple = bool(upd.get("multiple"))
        candidate, warn_code = _bounded_canvas_replace(
            art_target.content, pat, rep, multiple=multiple
        )
        if warn_code:
            _warn(warn_code)
            art_target.incomplete = True
            art_target.skipped_updates += 1
            continue
        if candidate is not None:
            art_target.content = candidate
    return art_target.title


def _extract_asset_pointers(media_dict: dict[str, Any]) -> list[str]:
    """Enumerate and deduplicate ALL asset pointers on a multimodal media object."""
    out: list[str] = []
    seen: set[str] = set()

    def _add(val: Any) -> None:
        if isinstance(val, str) and val.strip():
            s = val.strip()
            if s not in seen:
                seen.add(s)
                out.append(s)

    _add(media_dict.get("asset_pointer"))
    for nested_key in ("audio_asset_pointer", "video_container_asset_pointer"):
        nested = media_dict.get(nested_key)
        if isinstance(nested, dict):
            _add(nested.get("asset_pointer"))
    frames = media_dict.get("frames_asset_pointers")
    if isinstance(frames, list):
        for item in frames:
            if isinstance(item, str):
                _add(item)
            elif isinstance(item, dict):
                _add(item.get("asset_pointer"))
    return out


def _resolve_asset_filename(pointer: str, asset_names: dict[str, str]) -> str:
    """Resolve ``file-service://`` or ``sediment://`` pointers via asset_names map."""
    if not pointer:
        return "asset"
    if pointer in asset_names:
        return asset_names[pointer]
    bare = pointer
    for prefix in ("file-service://", "sediment://"):
        if bare.startswith(prefix):
            bare = bare[len(prefix) :]
            break
    if bare in asset_names:
        return asset_names[bare]
    base = bare.rsplit("/", 1)[-1]
    if base in asset_names:
        return asset_names[base]
    return pointer


def _extract_content(content: object) -> tuple[str, bool, list | None, bool]:
    """Return (text, is_reasoning, media_dicts, is_drift)."""
    if isinstance(content, str):
        return content, False, None, False
    if isinstance(content, list):
        return "\n".join(p for p in content if isinstance(p, str)), False, None, False
    if not isinstance(content, dict):
        return "", False, None, True
    ct = content.get("content_type")
    raw_parts = content.get("parts")
    parts = raw_parts if isinstance(raw_parts, list) else []

    if ct == "text":
        return "\n".join(p for p in parts if isinstance(p, str)), False, None, False

    if ct == "multimodal_text":
        texts: list[str] = []
        media: list[dict[str, Any]] = []
        for p in parts:
            if isinstance(p, str):
                texts.append(p)
            elif isinstance(p, dict):
                if p.get("content_type") == "audio_transcription":
                    transcript = p.get("text")
                    if isinstance(transcript, str) and transcript.strip():
                        texts.append(transcript.strip())
                else:
                    media.append(p)
        return "\n".join(texts), False, media or None, False

    if ct == "thoughts":
        raw_ths = content.get("thoughts")
        ths = raw_ths if isinstance(raw_ths, list) else []
        body = "\n\n".join(
            str(t.get("content") or t.get("summary") or "") for t in ths if isinstance(t, dict)
        )
        return body, True, None, False

    if ct == "reasoning_recap":
        c_val = content.get("content")
        return (c_val if isinstance(c_val, str) else ""), True, None, False

    if ct == "code":
        raw_text = content.get("text")
        body = (
            raw_text
            if isinstance(raw_text, str) and raw_text
            else "\n".join(p for p in parts if isinstance(p, str))
        )
        lang = content.get("language")
        return markdown_code_fence(body, lang if isinstance(lang, str) else ""), False, None, False

    if ct == "execution_output":
        out_text = content.get("text")
        if isinstance(out_text, str) and out_text.strip():
            return markdown_code_fence(out_text, ""), False, None, False
        return "", False, None, False

    if ct == "tether_browsing_display":
        res = content.get("result") or content.get("summary")
        return (res if isinstance(res, str) else ""), False, None, False

    if ct in ("tether_quote", "sonic_webpage"):
        q_title = content.get("title")
        q_url = content.get("url")
        q_text = content.get("text")
        header = ""
        if isinstance(q_title, str) and q_title.strip():
            header = (
                f"[{q_title.strip()}]({q_url.strip()})"
                if isinstance(q_url, str) and q_url.strip()
                else q_title.strip()
            )
        elif isinstance(q_url, str) and q_url.strip():
            header = q_url.strip()
        body_s = q_text.strip() if isinstance(q_text, str) else ""
        if header and body_s:
            return f"> **{header}**\n> {body_s}", False, None, False
        return header or body_s, False, None, False

    if ct == "system_error":
        err_name = content.get("name")
        err_text = content.get("text")
        name_s = err_name.strip() if isinstance(err_name, str) else ""
        text_s = err_text.strip() if isinstance(err_text, str) else ""
        if name_s and text_s:
            return f"[{name_s}] {text_s}", False, None, False
        return text_s or name_s, False, None, False

    if ct in ("app_pairs", "computer_output", "super_widget"):
        txt = content.get("text")
        if isinstance(txt, str) and txt.strip():
            return txt.strip(), False, None, False
        return "\n".join(p for p in parts if isinstance(p, str)), False, None, False

    txt = "\n".join(p for p in parts if isinstance(p, str))
    return txt, False, None, ct not in _KNOWN_CONTENT_TYPES


def _attachments(
    metadata: dict, idx: int, asset_names: dict[str, str] | None = None
) -> list[AttachmentRef]:
    out: list[AttachmentRef] = []
    resolved = asset_names or {}
    for att in metadata.get("attachments") or []:
        if not isinstance(att, dict) or att.get("is_big_paste"):
            continue
        raw_id = att.get("id")
        id_s = str(raw_id) if isinstance(raw_id, str) and raw_id else None
        raw_name = att.get("name")
        fname = (
            str(raw_name).strip()
            if isinstance(raw_name, str) and raw_name.strip()
            else (_resolve_asset_filename(id_s, resolved) if id_s else "attachment")
        )
        out.append(
            AttachmentRef(
                filename=fname,
                file_type=att.get("mime_type") or att.get("mimeType"),
                original_path=id_s,
                source_message_index=idx,
            )
        )
    return out


def _mapping_has_visible_messages(mapping: dict) -> bool:
    """Return True if *mapping* contains any user/assistant message node (even if unwalkable)."""
    for node in mapping.values():
        if not isinstance(node, dict):
            continue
        msg = node.get("message")
        if not isinstance(msg, dict):
            continue
        author = msg.get("author")
        role = author.get("role") if isinstance(author, dict) else None
        if role in ("user", "assistant"):
            return True
    return False


def _guess_leaf(mapping: dict) -> str | None:
    """If current_node is missing, pick the leaf node with the latest ``create_time``."""
    parents = {n.get("parent") for n in mapping.values() if isinstance(n, dict)}
    leaves: list[tuple[str, dict]] = [
        (nid, node)
        for nid, node in mapping.items()
        if isinstance(node, dict) and nid not in parents and isinstance(node.get("message"), dict)
    ]

    def _leaf_ts(pair: tuple[str, dict]) -> float:
        raw_ts = (pair[1].get("message") or {}).get("create_time")
        try:
            return float(raw_ts) if raw_ts is not None else 0.0
        except (TypeError, ValueError):
            return 0.0

    if leaves:
        return max(leaves, key=_leaf_ts)[0]
    msg_nodes: list[tuple[str, dict]] = [
        (nid, node)
        for nid, node in mapping.items()
        if isinstance(node, dict) and isinstance(node.get("message"), dict)
    ]
    if msg_nodes:
        return max(msg_nodes, key=_leaf_ts)[0]
    return next(iter(mapping), None)


def _find_custom_instructions(settings) -> str:
    """Search settings for custom-instruction-like fields (keys vary across exports)."""
    hits: list[str] = []

    def walk(obj):
        if isinstance(obj, dict):
            if parse_dnr_flag(obj)[0]:
                return
            for k, v in obj.items():
                kl = str(k).lower()
                if (
                    isinstance(v, str)
                    and v.strip()
                    and (
                        "custom_instruction" in kl
                        or "about_user" in kl
                        or "about_model" in kl
                        or "user_profile" in kl
                    )
                ):
                    hits.append(f"{k}: {v}")
                else:
                    walk(v)
        elif isinstance(obj, list):
            for v in obj:
                walk(v)

    walk(settings)
    return "\n\n".join(hits)
