"""Claude export parser.

Ground truth (see docs/ARCHITECTURE.md):
- ``conversations.json`` with ``chat_messages`` (linear array)
- ``content`` is always a list of typed blocks; ``text`` is always present
  -> use ``text`` for the body; mine ``content`` blocks for thinking + artifacts
- block types: text | tool_use | tool_result | thinking | token_budget | flag
- branching via ``parent_message_uuid`` (no current_node) -> latest-timestamp leaf
- artifacts have no single mechanism (ADR-0011): create_file/str_replace replay,
  widget tools (e.g. visualize:show_widget -> widget_code), classic ``artifacts`` block,
  plus a payload heuristic. tool_use is otherwise MCP/integration noise.
- ``memories.json`` is one blob: list[1] of {conversations_memory: str, account_uuid}
- ``projects/`` is a DIRECTORY of per-uuid json
- ``design_chats/`` use a DIFFERENT message schema (``role`` not ``sender``, no top-level
  ``text``, ``content`` is a dict with ``content``/``contentBlocks``) -> separate parse path
- no ``model`` field anywhere
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from ..archive import Archive, FileTooLargeError
from ..util import count_words, normalize_iso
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

# Tools whose output is a real artifact (ADR-0011). tool_use otherwise = MCP/integration noise.
_FS_CREATE = {"create_file", "make_file", "write_file"}
_FS_EDIT = {"str_replace", "edit_file"}
_CLASSIC = {"artifacts", "artifact", "make_artifact"}
_UNSUPPORTED_PLACEHOLDER = "this block is not supported on your current device yet"
# fallback heuristic: tool input fields that carry a substantial content payload
_PAYLOAD_KEYS = ("file_text", "widget_code", "content", "source", "code")
_PAYLOAD_MIN = 500


class ClaudeParser(BaseParser):
    source = "claude"

    def __init__(self, *, include_thinking: bool = False, include_branches: bool = False) -> None:
        self.include_thinking = include_thinking
        self.include_branches = include_branches

    # -- detection ----------------------------------------------------
    @staticmethod
    def detect(zip_path: Path) -> bool:
        try:
            with Archive(zip_path) as ar:
                files = list(
                    dict.fromkeys(
                        ar.find("conversations.json") + ar.find_glob("conversations-*.json")
                    )
                )
                for f in files:
                    if '"chat_messages"' in ar.peek(f):
                        return True
                return bool(
                    ar.find_under_dir("claude_code_cloud", "channel_session_transcripts.json")
                    or ar.find("channel_session_transcripts.json")
                )
        except Exception:
            return False

    # -- parse --------------------------------------------------------
    def parse(self, zip_path: Path) -> list[NormalizedConversation]:
        out: list[NormalizedConversation] = []
        self.duplicates_dropped = 0
        with Archive(zip_path) as ar:
            conv_files = list(
                dict.fromkeys(ar.find("conversations.json") + ar.find_glob("conversations-*.json"))
            )
            for name in conv_files:
                out.extend(self._parse_conversation_file(ar, name))
            apply_conflicting_dnr_exclusions(out)
            out, dropped_dups = deduplicate_cross_shard_conversations(out)
            self.duplicates_dropped = dropped_dups
            # design_chats use a DIFFERENT schema (role/contentBlocks, not sender/text/content)
            for name in ar.find_under_dir("design_chats", "*.json"):
                out.extend(self._parse_design_chat_file(ar, name))
            # Dec 2026 claude_code_cloud channel session transcripts (grouped by session_id)
            out.extend(self._parse_claude_code_cloud(ar))
            dnr_project_uuids: set[str] = set()
            ambig_project_uuids: set[str] = set()
            projects = self._parse_projects(
                ar,
                dnr_project_uuids_out=dnr_project_uuids,
                ambig_project_uuids_out=ambig_project_uuids,
            )
            project_names = {
                str(p.metadata["project_uuid"]): str(p.metadata.get("project") or p.title)
                for p in projects
                if p.kind == "project" and p.metadata.get("project_uuid")
            }
            out.extend(
                self._parse_memories(
                    ar,
                    project_names,
                    dnr_project_uuids=dnr_project_uuids,
                    ambig_project_uuids=ambig_project_uuids,
                )
            )
            out.extend(projects)
        return out

    def _parse_conversation_file(self, ar, name) -> list[NormalizedConversation]:
        out: list[NormalizedConversation] = []
        try:
            for raw in ar.iter_json_array(name):
                if not isinstance(raw, dict):
                    continue
                try:
                    conv = self._parse_conversation(raw, name, "chat_messages")
                except Exception as exc:  # noqa: BLE001 - degrade per record, never abort
                    out.append(self._record_error_stub(name, exc))
                    continue
                if conv is not None:
                    out.append(conv)
        except Exception as exc:  # noqa: BLE001
            out.append(self._error_stub(name, exc))
        return out

    def _parse_design_chat_file(self, ar, name) -> list[NormalizedConversation]:
        out: list[NormalizedConversation] = []
        try:
            for raw in ar.iter_json_array(name):
                if not isinstance(raw, dict):
                    continue
                try:
                    conv = self._parse_design_chat(raw, name)
                except Exception as exc:  # noqa: BLE001 - degrade per record, never abort
                    out.append(self._record_error_stub(name, exc))
                    continue
                if conv is not None:
                    out.append(conv)
        except Exception as exc:  # noqa: BLE001
            out.append(self._error_stub(name, exc))
        return out

    def _parse_design_chat(self, raw, name) -> NormalizedConversation | None:
        """Design chats: messages have `role` (not `sender`), no top-level `text`, and
        `content` is a DICT (`content` string + `contentBlocks` + `attachments`)."""
        raw_cid = raw.get("uuid") or raw.get("id")
        raw_msgs = raw.get("messages")
        if not isinstance(raw_msgs, list):
            raw_msgs = []
        messages: list[NormalizedMessage] = []
        attachments: list[AttachmentRef] = []
        artifacts: list[EmbeddedArtifact] = []
        for idx, m in enumerate(raw_msgs):
            if not isinstance(m, dict):
                continue
            raw_role = str(m.get("role") or "").lower()
            role = "user" if raw_role in ("user", "human") else "assistant"
            c = m.get("content")
            body = ""
            ts = m.get("created_at")
            if isinstance(c, dict):
                c_text = c.get("content")
                block_texts: list[str] = []
                for b in c.get("contentBlocks") or []:
                    if not isinstance(b, dict):
                        continue
                    if isinstance(b.get("text"), str) and b["text"].strip():
                        block_texts.append(b["text"])
                    tc = b.get("toolCall")
                    if isinstance(tc, dict):
                        tc_name = str(tc.get("name") or tc.get("tool") or "toolCall")
                        tc_inp = tc.get("input") or tc.get("arguments") or {}
                        if isinstance(tc_inp, dict):
                            for key in _PAYLOAD_KEYS:
                                val = tc_inp.get(key)
                                if isinstance(val, str) and len(val) >= _PAYLOAD_MIN:
                                    raw_t = tc_inp.get("title")
                                    art_t = (
                                        raw_t.strip()
                                        if isinstance(raw_t, str) and raw_t.strip()
                                        else f"{tc_name}:{key}"
                                    )
                                    artifacts.append(
                                        EmbeddedArtifact(
                                            title=art_t,
                                            content=val,
                                            source_message_index=idx,
                                            tool=tc_name,
                                        )
                                    )
                                    break
                body = (
                    c_text if isinstance(c_text, str) and c_text.strip() else "\n".join(block_texts)
                )
                for att in c.get("attachments") or []:
                    if not isinstance(att, dict):
                        continue
                    att_name = att.get("name") or att.get("file_name") or att.get("id")
                    att_type = att.get("type") or att.get("file_type")
                    att_content = att.get("content") or att.get("extracted_content")
                    att_id = att.get("id")
                    attachments.append(
                        AttachmentRef(
                            filename=str(att_name)
                            if isinstance(att_name, str) and att_name
                            else "attachment",
                            file_type=att_type if isinstance(att_type, str) else None,
                            extracted_text=att_content if isinstance(att_content, str) else None,
                            original_path=att_id if isinstance(att_id, str) else None,
                            source_message_index=idx,
                        )
                    )
                ts = c.get("timestamp") or ts
            elif isinstance(c, str):
                body = c
            elif isinstance(c, list):
                body = "\n".join(
                    b.get("text", "")
                    for b in c
                    if isinstance(b, dict) and isinstance(b.get("text"), str)
                )
            if body:
                messages.append(
                    NormalizedMessage(role=role, content=body, timestamp=normalize_iso(ts))
                )
        is_dnr, is_ambig_dnr = parse_dnr_flag(raw)
        if not messages and not artifacts:
            if not is_dnr or not (isinstance(raw_cid, str) and raw_cid.strip()):
                return None
        title = str(raw.get("title") or "Untitled design chat")
        first_body = (
            messages[0].content if messages else (artifacts[0].content if artifacts else "")
        )
        cid = (
            str(raw_cid).strip()
            if isinstance(raw_cid, str) and raw_cid.strip()
            else _anon_id("claude-design", title, first_body)
        )
        proj_ref = raw.get("project") or raw.get("project_uuid")
        project_uuid = (
            proj_ref.get("uuid")
            if isinstance(proj_ref, dict)
            else (str(proj_ref) if isinstance(proj_ref, str) and proj_ref.strip() else None)
        )
        meta: dict = {"source_file": name, "design_chat": True, "has_artifacts": bool(artifacts)}
        if project_uuid:
            meta["project_uuid"] = project_uuid
        if is_ambig_dnr:
            meta["ambiguous_dnr"] = True
        return NormalizedConversation(
            id=cid,
            source="claude",
            title=title,
            created_at=normalize_iso(raw.get("created_at")) or "",
            updated_at=normalize_iso(raw.get("updated_at")) or "",
            messages=messages,
            message_count=len(messages),
            user_word_count=sum(count_words(x.content) for x in messages if x.role == "user"),
            assistant_word_count=sum(
                count_words(x.content) for x in messages if x.role == "assistant"
            ),
            do_not_remember=is_dnr,
            artifacts=artifacts,
            attachments=attachments,
            metadata=meta,
        )

    def _parse_conversation(self, raw, name, msg_key) -> NormalizedConversation | None:
        warnings: list[str] = []
        raw_cid = raw.get("uuid")
        raw_msgs = raw.get(msg_key)
        if not isinstance(raw_msgs, list):
            if raw_msgs is not None:
                raise TypeError(f"{msg_key} must be a list")
            raw_msgs = []
        ordered = self._canonical_thread(raw_msgs)

        messages: list[NormalizedMessage] = []
        artifacts: list[EmbeddedArtifact] = []
        attachments: list[AttachmentRef] = []
        files_state: dict[str, dict] = {}  # path -> {content, msg_index} for fs replay
        classic_state: dict[str, EmbeddedArtifact] = {}  # id/title -> artifact for update replay
        has_reasoning = False
        for idx, m in enumerate(ordered):
            sender = m.get("sender")
            role = "user" if sender == "human" else "assistant"
            raw_text = m.get("text")
            body = raw_text if isinstance(raw_text, str) else ""
            blocks = m.get("content")
            thinking_parts: list[str] = []
            if isinstance(blocks, list):
                reasoning, drift, block_texts, thinking_parts = self._mine_blocks(
                    blocks, idx, artifacts, files_state, classic_state, attachments
                )
                has_reasoning = has_reasoning or reasoning
                warnings.extend(drift)
                if block_texts:
                    joined_blocks = "\n".join(block_texts)
                    body_s = body.strip()
                    blocks_s = joined_blocks.strip()
                    if (
                        not body_s
                        or _UNSUPPORTED_PLACEHOLDER in body_s.lower()
                        or len(blocks_s) > int(len(body_s) * 1.2) + 40
                    ):
                        body = joined_blocks
            for att in self._attachments(m, idx):
                attachments.append(att)
            msg_ts = normalize_iso(m.get("created_at"))
            if self.include_thinking and thinking_parts:
                messages.append(
                    NormalizedMessage(
                        role="assistant",
                        content="\n\n".join(thinking_parts),
                        timestamp=msg_ts,
                        is_reasoning=True,
                    )
                )
            if body:
                messages.append(
                    NormalizedMessage(
                        role=role,
                        content=body,
                        timestamp=msg_ts,
                    )
                )
        # finalize filesystem-replay artifacts (final state per path)
        for path, st in files_state.items():
            artifacts.append(
                EmbeddedArtifact(
                    title=path,
                    content=st["content"],
                    source_message_index=st["index"],
                    tool="create_file",
                    media_type=path.rsplit(".", 1)[-1] if "." in path else None,
                )
            )

        is_dnr, is_ambig_dnr = parse_dnr_flag(raw)
        if not messages and not artifacts:
            if not is_dnr or not (isinstance(raw_cid, str) and raw_cid.strip()):
                return None

        meta: dict = {
            "source_file": name,
            "parse_warnings": warnings,
            "has_reasoning": has_reasoning,
            "has_artifacts": bool(artifacts),
        }
        proj_ref = raw.get("project_uuid") or raw.get("project")
        if isinstance(proj_ref, dict) and proj_ref.get("uuid"):
            meta["project_uuid"] = str(proj_ref["uuid"])
        elif isinstance(proj_ref, str) and proj_ref.strip():
            meta["project_uuid"] = proj_ref.strip()

        title = str(raw.get("name") or "Untitled")
        first_body = (
            messages[0].content if messages else (artifacts[0].content if artifacts else "")
        )
        cid = (
            str(raw_cid).strip()
            if isinstance(raw_cid, str) and raw_cid.strip()
            else _anon_id("claude", title, first_body)
        )
        raw_summary = raw.get("summary")
        clean_summary = (
            raw_summary.strip() if isinstance(raw_summary, str) and raw_summary.strip() else None
        )
        if is_ambig_dnr:
            meta["ambiguous_dnr"] = True
        omitted_endpoints, omitted_msgs, alt_branches = self._extract_off_main_branches(
            raw_msgs,
            ordered,
            collect_branches=self.include_branches,
        )
        if omitted_endpoints or omitted_msgs:
            meta["omitted_branch_endpoints"] = omitted_endpoints
            meta["omitted_branch_messages"] = omitted_msgs
            if self.include_branches:
                meta["branches_included"] = True
        return NormalizedConversation(
            id=cid,
            source="claude",
            title=title,
            created_at=normalize_iso(raw.get("created_at")) or "",
            updated_at=normalize_iso(raw.get("updated_at")) or "",
            messages=messages,
            model=None,  # Claude exports carry no model field
            message_count=len(messages),
            user_word_count=sum(count_words(x.content) for x in messages if x.role == "user"),
            assistant_word_count=sum(
                count_words(x.content) for x in messages if x.role == "assistant"
            ),
            summary=clean_summary,
            do_not_remember=is_dnr,
            artifacts=artifacts,
            attachments=attachments,
            alternate_branches=alt_branches,
            omitted_branch_endpoints=omitted_endpoints,
            omitted_branch_messages=omitted_msgs,
            metadata=meta,
        )

    # -- artifact / block mining (ADR-0011) ---------------------------
    @staticmethod
    def _mine_blocks(
        blocks, idx, artifacts, files_state, classic_state=None, attachments=None
    ) -> tuple[bool, list[str], list[str], list[str]]:
        if classic_state is None:
            classic_state = {}
        has_reasoning = False
        drift: list[str] = []
        block_texts: list[str] = []
        thinking_parts: list[str] = []
        for b in blocks:
            if not isinstance(b, dict):
                continue
            btype = b.get("type")
            if btype == "text":
                txt = b.get("text")
                if isinstance(txt, str) and txt.strip():
                    block_texts.append(txt)
                continue
            if btype == "thinking":
                has_reasoning = True
                t_body = b.get("thinking") or b.get("text")
                if isinstance(t_body, str) and t_body.strip():
                    thinking_parts.append(t_body.strip())
                continue
            if btype == "injected_prompt_block":
                # System-injected prompt wrapper boilerplate: recognize and skip cleanly.
                continue
            if btype in ("document", "image"):
                if attachments is not None:
                    raw_src = b.get("source")
                    src_obj: dict = raw_src if isinstance(raw_src, dict) else {}
                    fname = (
                        b.get("title")
                        or b.get("name")
                        or b.get("file_name")
                        or src_obj.get("filename")
                        or btype
                    )
                    mtype = b.get("media_type") or src_obj.get("media_type") or btype
                    extracted: str | None = None
                    if btype == "document":
                        raw_doc_txt = b.get("text") or b.get("content")
                        if isinstance(raw_doc_txt, str) and raw_doc_txt.strip():
                            extracted = raw_doc_txt
                        elif (
                            src_obj.get("type") == "text"
                            and isinstance(src_obj.get("data"), str)
                            and src_obj["data"].strip()
                        ):
                            extracted = src_obj["data"]
                    raw_orig = (
                        b.get("id")
                        or b.get("file_uuid")
                        or src_obj.get("file_id")
                        or src_obj.get("id")
                        or src_obj.get("url")
                    )
                    safe_fname = str(fname) if isinstance(fname, str) and fname else btype
                    orig_path = (
                        str(raw_orig).strip()
                        if isinstance(raw_orig, str) and raw_orig.strip()
                        else (f"inline:{btype}:{idx}:{safe_fname}" if not extracted else None)
                    )
                    attachments.append(
                        AttachmentRef(
                            filename=safe_fname,
                            file_type=mtype if isinstance(mtype, str) else None,
                            extracted_text=extracted,
                            original_path=orig_path,
                            source_message_index=idx,
                        )
                    )
                continue
            if btype not in (
                "tool_use",
                "tool_call",
                "tool_result",
                "text",
                "thinking",
                "token_budget",
                "flag",
                "document",
                "image",
                "injected_prompt_block",
            ):
                drift.append(f"FORMAT_DRIFT block.type={btype!r}")
            if btype not in ("tool_use", "tool_call"):
                continue
            raw_name = b.get("name") or b.get("tool_name")
            name = raw_name.strip() if isinstance(raw_name, str) else ""
            inp = b.get("input") or b.get("arguments") or {}
            if not isinstance(inp, dict):
                continue
            base = name.split(":")[-1].lower()
            raw_path = inp.get("path")
            safe_path = raw_path if isinstance(raw_path, str) and raw_path.strip() else None
            if base in _FS_CREATE and safe_path:
                ft = inp.get("file_text")
                files_state[safe_path] = {
                    "content": ft if isinstance(ft, str) else "",
                    "index": idx,
                }
            elif base in _FS_EDIT and safe_path:
                st = files_state.get(safe_path)
                old_s, new_s = inp.get("old_str"), inp.get("new_str")
                if st is not None and isinstance(old_s, str):
                    st["content"] = st["content"].replace(
                        old_s, new_s if isinstance(new_s, str) else "", 1
                    )
                elif st is None:
                    drift.append(f"str_replace before create_file: {safe_path}")
            elif base in _CLASSIC or "show_widget" in base or "widget" in base:
                cmd = str(inp.get("command") or "").strip().lower()
                raw_id = inp.get("id")
                raw_title = inp.get("title")
                art_title = (
                    raw_title.strip()
                    if isinstance(raw_title, str) and raw_title.strip()
                    else (name or "artifact")
                )
                art_key = (
                    raw_id.strip() if isinstance(raw_id, str) and raw_id.strip() else art_title
                )
                raw_media = inp.get("language") or inp.get("type")
                art_media = (
                    raw_media.strip()
                    if isinstance(raw_media, str) and raw_media.strip()
                    else ("html" if ("widget" in base) else None)
                )
                if base in _CLASSIC and cmd in ("update", "rewrite") and art_key in classic_state:
                    existing_art = classic_state[art_key]
                    old_s = inp.get("old_str")
                    new_s = inp.get("new_str")
                    if cmd == "update" and isinstance(old_s, str):
                        existing_art.content = existing_art.content.replace(
                            old_s, new_s if isinstance(new_s, str) else "", 1
                        )
                    else:
                        new_payload = inp.get("content") or inp.get("source")
                        if isinstance(new_payload, str) and new_payload:
                            existing_art.content = new_payload
                    if art_media and not existing_art.media_type:
                        existing_art.media_type = art_media
                    continue

                payload = inp.get("widget_code") or inp.get("content") or inp.get("source")
                if isinstance(payload, str) and payload:
                    art_obj = EmbeddedArtifact(
                        title=art_title,
                        content=payload,
                        source_message_index=idx,
                        tool=name,
                        media_type=art_media,
                    )
                    artifacts.append(art_obj)
                    if base in _CLASSIC and art_key:
                        classic_state[art_key] = art_obj
            else:
                # fallback heuristic: a substantial content payload => candidate artifact
                for key in _PAYLOAD_KEYS:
                    val = inp.get(key)
                    if isinstance(val, str) and len(val) >= _PAYLOAD_MIN:
                        raw_title = inp.get("title")
                        art_title = (
                            raw_title.strip()
                            if isinstance(raw_title, str) and raw_title.strip()
                            else f"{name}:{key}"
                        )
                        artifacts.append(
                            EmbeddedArtifact(
                                title=art_title,
                                content=val,
                                source_message_index=idx,
                                tool=name,
                            )
                        )
                        break
        return has_reasoning, drift, block_texts, thinking_parts

    @staticmethod
    def _attachments(message, idx) -> list[AttachmentRef]:
        out: list[AttachmentRef] = []
        seen_files: set[tuple[str, str | None]] = set()
        raw_atts = message.get("attachments")
        for a in raw_atts if isinstance(raw_atts, list) else []:
            if isinstance(a, dict):
                out.append(
                    AttachmentRef(
                        filename=a.get("file_name") or "attachment",
                        file_type=a.get("file_type"),
                        extracted_text=a.get("extracted_content"),
                        source_message_index=idx,
                    )
                )
        raw_files = message.get("files")
        for f in raw_files if isinstance(raw_files, list) else []:
            if isinstance(f, dict):
                fname = f.get("file_name") or "file"
                orig = f.get("file_uuid")
                seen_files.add((str(fname), str(orig) if isinstance(orig, str) else None))
                out.append(
                    AttachmentRef(
                        filename=fname,
                        file_type=f.get("file_type") or f.get("mime_type"),
                        original_path=orig,
                        source_message_index=idx,
                    )
                )
        raw_files_v2 = message.get("files_v2")
        for f2 in raw_files_v2 if isinstance(raw_files_v2, list) else []:
            if not isinstance(f2, dict):
                continue
            fname = f2.get("file_name") or f2.get("name") or "file"
            orig = f2.get("file_uuid") or f2.get("id")
            orig_s = str(orig) if isinstance(orig, str) and orig else None
            key = (str(fname), orig_s)
            if key in seen_files:
                continue
            seen_files.add(key)
            ftype = f2.get("file_kind") or f2.get("mime_type") or f2.get("file_type")
            out.append(
                AttachmentRef(
                    filename=str(fname),
                    file_type=ftype if isinstance(ftype, str) else None,
                    original_path=orig_s,
                    source_message_index=idx,
                )
            )
        return out

    @staticmethod
    def _canonical_thread(messages: list) -> list:
        """Resolve branching via parent_message_uuid (including competing null-parent roots);
        pick the latest-timestamp leaf and walk its chain. Falls back to input order when
        there is no branching or chain resolution is empty."""
        valid_msgs = [m for m in messages if isinstance(m, dict)]
        uuid_msgs = [m for m in valid_msgs if isinstance(m.get("uuid"), str) and m["uuid"].strip()]
        by_uuid = {m["uuid"]: m for m in uuid_msgs}
        child_count: dict[str | None, int] = {}
        for m in uuid_msgs:
            p = m.get("parent_message_uuid")
            p_key = p if isinstance(p, str) and p.strip() else None
            child_count[p_key] = child_count.get(p_key, 0) + 1
        parents = {
            m.get("parent_message_uuid")
            for m in uuid_msgs
            if isinstance(m.get("parent_message_uuid"), str) and m["parent_message_uuid"].strip()
        }
        branched = any(c > 1 for p, c in child_count.items() if p is not None) or (
            child_count.get(None, 0) > 1 and bool(parents)
        )
        if not branched:
            return valid_msgs
        leaves = [m for m in uuid_msgs if m["uuid"] not in parents]
        if not leaves:
            return valid_msgs
        leaf = max(
            leaves,
            key=lambda m: str(normalize_iso(m.get("created_at")) or m.get("created_at") or ""),
        )
        chain, seen = [], set()
        cur = leaf.get("uuid")
        while isinstance(cur, str) and cur in by_uuid and cur not in seen:
            seen.add(cur)
            node = by_uuid[cur]
            chain.append(node)
            cur = node.get("parent_message_uuid")
        chain.reverse()
        return chain or valid_msgs

    @staticmethod
    def _extract_off_main_branches(
        raw_msgs: list,
        active_thread: list,
        *,
        collect_branches: bool = False,
    ) -> tuple[int, int, list[AlternateBranch]]:
        """Count omitted conversational branch endpoints & messages (no tool/system nodes)."""
        valid_msgs = [m for m in raw_msgs if isinstance(m, dict)]
        uuid_msgs = [m for m in valid_msgs if isinstance(m.get("uuid"), str) and m["uuid"].strip()]
        if not uuid_msgs:
            return 0, 0, []
        by_uuid = {m["uuid"]: m for m in uuid_msgs}
        active_uuids = {
            m["uuid"]
            for m in active_thread
            if isinstance(m, dict) and isinstance(m.get("uuid"), str) and m["uuid"].strip()
        }
        off_msgs: dict[str, tuple[NormalizedMessage, str]] = {}
        for m in uuid_msgs:
            uid = m["uuid"]
            if uid in active_uuids:
                continue
            sender = str(m.get("sender") or "").strip().lower()
            if sender in ("human", "user"):
                role = "user"
            elif sender == "assistant":
                role = "assistant"
            else:
                continue
            raw_text = m.get("text")
            body = raw_text if isinstance(raw_text, str) else ""
            blocks = m.get("content")
            if isinstance(blocks, list):
                text_parts = [
                    b["text"]
                    for b in blocks
                    if isinstance(b, dict)
                    and b.get("type") == "text"
                    and isinstance(b.get("text"), str)
                    and b["text"].strip()
                ]
                if text_parts:
                    joined = "\n".join(text_parts)
                    if (
                        not body.strip()
                        or _UNSUPPORTED_PLACEHOLDER in body.lower()
                        or len(joined.strip()) > int(len(body.strip()) * 1.2) + 40
                    ):
                        body = joined
            if not body.strip():
                continue
            ts = normalize_iso(m.get("created_at"))
            off_msgs[uid] = (
                NormalizedMessage(role=role, content=body, timestamp=ts),
                str(ts or m.get("created_at") or ""),
            )

        if not off_msgs:
            return 0, 0, []

        has_off_child: set[str] = set()
        for uid in off_msgs:
            seen_walk: set[str] = {uid}
            cur = by_uuid[uid].get("parent_message_uuid")
            while isinstance(cur, str) and cur and cur not in seen_walk:
                seen_walk.add(cur)
                if cur in active_uuids:
                    break
                if cur in off_msgs:
                    has_off_child.add(cur)
                    break
                pnode = by_uuid.get(cur)
                cur = pnode.get("parent_message_uuid") if isinstance(pnode, dict) else None

        endpoints = sorted(
            (uid for uid in off_msgs if uid not in has_off_child),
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
            cur = ep
            while isinstance(cur, str) and cur and cur not in seen_walk:
                seen_walk.add(cur)
                if cur in active_uuids:
                    break
                if cur in off_msgs:
                    chain_msgs.append(off_msgs[cur][0])
                pnode = by_uuid.get(cur)
                cur = pnode.get("parent_message_uuid") if isinstance(pnode, dict) else None
            chain_msgs.reverse()
            if chain_msgs:
                branches.append(AlternateBranch(messages=chain_msgs, branch_index=idx_b))
        return n_endpoints, n_messages, branches

    # -- claude_code_cloud transcripts --------------------------------
    def _parse_claude_code_cloud(self, ar: Archive) -> list[NormalizedConversation]:
        """Parse Dec 2026 ``claude_code_cloud/channel_session_transcripts.json`` aggregated
        across ALL matching transcript files before grouping by ``session_id``."""
        files = ar.find_under_dir(
            "claude_code_cloud", "channel_session_transcripts.json"
        ) or ar.find("channel_session_transcripts.json")
        if not files:
            return []
        out: list[NormalizedConversation] = []
        grouped: dict[str, list[tuple[str, dict]]] = {}
        for fname in files:
            try:
                data = ar.read_json(fname)
            except Exception as exc:  # noqa: BLE001
                out.append(self._error_stub(fname, exc))
                continue
            if isinstance(data, dict):
                raw_rows = (
                    data.get("claude_code_cloud")
                    or data.get("transcripts")
                    or data.get("sessions")
                    or []
                )
            elif isinstance(data, list):
                raw_rows = data
            else:
                raw_rows = []
            if not isinstance(raw_rows, list):
                continue

            missing_sid_count = 0
            for row in raw_rows:
                if not isinstance(row, dict):
                    continue
                sid = row.get("session_id")
                if not isinstance(sid, str) or not sid.strip():
                    missing_sid_count += 1
                    continue
                grouped.setdefault(sid.strip(), []).append((fname, row))
            if missing_sid_count:
                out.append(
                    self._record_error_stub(
                        fname,
                        ValueError(
                            f"skipped {missing_sid_count} ambiguous cloud row(s) missing session_id"
                        ),
                    )
                )

        for sid, tagged_rows in grouped.items():
            primary_fname = tagged_rows[0][0]
            try:
                ordered = sorted(
                    tagged_rows,
                    key=lambda pair: str(
                        normalize_iso(pair[1].get("created_at")) or pair[1].get("created_at") or ""
                    ),
                )
                messages: list[NormalizedMessage] = []
                artifacts: list[EmbeddedArtifact] = []
                attachments: list[AttachmentRef] = []
                files_state: dict[str, dict] = {}
                classic_state: dict[str, EmbeddedArtifact] = {}
                warnings: list[str] = []
                has_reasoning = False
                timestamps: list[str] = []

                for idx, (_src_fname, m) in enumerate(ordered):
                    raw_role = str(m.get("role") or m.get("sender") or "").lower()
                    role = "user" if raw_role in ("user", "human") else "assistant"
                    ts = normalize_iso(m.get("created_at"))
                    if ts:
                        timestamps.append(ts)
                    c = m.get("content")
                    body = ""
                    thinking_parts: list[str] = []
                    if isinstance(c, list):
                        reasoning, drift, block_texts, thinking_parts = self._mine_blocks(
                            c, idx, artifacts, files_state, classic_state, attachments
                        )
                        has_reasoning = has_reasoning or reasoning
                        warnings.extend(drift)
                        body = "\n".join(block_texts)
                    elif isinstance(c, str):
                        body = c
                    if self.include_thinking and thinking_parts:
                        messages.append(
                            NormalizedMessage(
                                role="assistant",
                                content="\n\n".join(thinking_parts),
                                timestamp=ts,
                                is_reasoning=True,
                            )
                        )
                    if body.strip():
                        messages.append(NormalizedMessage(role=role, content=body, timestamp=ts))

                for path, st in files_state.items():
                    artifacts.append(
                        EmbeddedArtifact(
                            title=path,
                            content=st["content"],
                            source_message_index=st["index"],
                            tool="create_file",
                            media_type=path.rsplit(".", 1)[-1] if "." in path else None,
                        )
                    )
                cloud_dnr = False
                cloud_ambig = False
                for _, row in ordered:
                    r_dnr, r_amb = parse_dnr_flag(row)
                    cloud_dnr = cloud_dnr or r_dnr
                    cloud_ambig = cloud_ambig or r_amb
                if not messages and not artifacts and not cloud_dnr:
                    continue
                cloud_meta: dict = {
                    "source_file": primary_fname,
                    "session_id": sid,
                    "claude_code_cloud": True,
                    "has_reasoning": has_reasoning,
                    "has_artifacts": bool(artifacts),
                    "parse_warnings": warnings,
                    "tags": ["claude-code-cloud"],
                }
                if cloud_ambig:
                    cloud_meta["ambiguous_dnr"] = True
                out.append(
                    NormalizedConversation(
                        id=f"claude-code-cloud::{sid}",
                        source="claude",
                        title=f"Claude Code Cloud Session ({sid[:12]})",
                        created_at=timestamps[0] if timestamps else "",
                        updated_at=timestamps[-1] if timestamps else "",
                        kind="conversation",
                        messages=messages,
                        message_count=len(messages),
                        user_word_count=sum(
                            count_words(x.content) for x in messages if x.role == "user"
                        ),
                        assistant_word_count=sum(
                            count_words(x.content) for x in messages if x.role == "assistant"
                        ),
                        do_not_remember=cloud_dnr,
                        artifacts=artifacts,
                        attachments=attachments,
                        metadata=cloud_meta,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                out.append(self._record_error_stub(primary_fname, exc))
        return out

    # -- native memory + projects -------------------------------------
    @staticmethod
    def _parse_memories(
        ar: Archive,
        project_names: dict[str, str] | None = None,
        *,
        dnr_project_uuids: set[str] | None = None,
        ambig_project_uuids: set[str] | None = None,
    ) -> list[NormalizedConversation]:
        files = ar.find("memories.json")
        if not files:
            return []
        out: list[NormalizedConversation] = []
        proj_mem_acc: dict[str, dict] = {}
        conv_mem_parts: list[str] = []
        dnr_conv_mem_parts: list[str] = []
        dnr_conv_mem_ambig = False
        mem_warnings: list[str] = []
        primary_file = files[0]
        for fname in files:
            try:
                data = ar.read_json(fname)
            except Exception as exc:  # noqa: BLE001
                out.append(ClaudeParser._error_stub(fname, exc))
                continue
            entries = data if isinstance(data, list) else ([data] if isinstance(data, dict) else [])
            for obj in entries:
                if not isinstance(obj, dict):
                    mem_warnings.append(f"FORMAT_DRIFT memories.entry={type(obj).__name__}")
                    continue
                entry_dnr, entry_ambig = parse_dnr_flag(obj)
                target_parts = dnr_conv_mem_parts if entry_dnr else conv_mem_parts
                if entry_ambig:
                    dnr_conv_mem_ambig = True
                blob = obj.get("conversations_memory")
                if isinstance(blob, str) and blob.strip():
                    if blob.strip() not in target_parts:
                        target_parts.append(blob.strip())
                elif blob is not None:
                    mem_warnings.append(
                        f"FORMAT_DRIFT memories.conversations_memory={type(blob).__name__}"
                    )
                    extracted = _flatten_structured_memory(blob)
                    if extracted and extracted not in target_parts:
                        target_parts.append(extracted)
                proj_mems = obj.get("project_memories")
                if isinstance(proj_mems, dict):
                    for proj_uuid, text in proj_mems.items():
                        item_dnr, item_ambig = entry_dnr, entry_ambig
                        if isinstance(text, dict):
                            sub_dnr, sub_ambig = parse_dnr_flag(text)
                            item_dnr = item_dnr or sub_dnr
                            item_ambig = item_ambig or sub_ambig
                        if isinstance(text, str):
                            clean_text = text.strip()
                        elif text is not None:
                            mem_warnings.append(
                                f"FORMAT_DRIFT memories.project_memory={type(text).__name__}"
                            )
                            clean_text = _flatten_structured_memory(text)
                        else:
                            clean_text = ""
                        puuid = str(proj_uuid).strip()
                        if not puuid:
                            continue
                        if dnr_project_uuids and puuid in dnr_project_uuids:
                            item_dnr = True
                        if ambig_project_uuids and puuid in ambig_project_uuids:
                            item_ambig = True
                        if not clean_text and not item_dnr:
                            continue
                        # Order-independent aggregation per project_uuid: if ANY duplicate
                        # entry for puuid is excluded, the merged project memory fails closed!
                        rec = proj_mem_acc.setdefault(
                            puuid,
                            {
                                "fname": fname,
                                "texts": [],
                                "dnr": False,
                                "ambig": False,
                                "saw_clean": False,
                                "saw_dnr": False,
                            },
                        )
                        if item_dnr:
                            rec["dnr"] = True
                            rec["saw_dnr"] = True
                        else:
                            rec["saw_clean"] = True
                        if item_ambig or (rec["saw_dnr"] and rec["saw_clean"]):
                            rec["ambig"] = True
                        if clean_text and clean_text not in rec["texts"]:
                            rec["texts"].append(clean_text)
                elif proj_mems is not None:
                    mem_warnings.append(
                        f"FORMAT_DRIFT memories.project_memories={type(proj_mems).__name__}"
                    )
        for puuid, rec in proj_mem_acc.items():
            clean_text = "\n\n".join(rec["texts"])
            if not clean_text and not rec["dnr"]:
                continue
            pname = (project_names or {}).get(puuid)
            title = (
                f"Claude Project Memory: {pname}"
                if pname
                else f"Claude Project Memory ({puuid[:8]})"
            )
            pm_meta: dict = {
                "source_file": rec["fname"],
                "project_uuid": puuid,
                "project": pname or puuid,
                "tags": ["claude-native-memory", "project-memory"],
                "parse_warnings": list(mem_warnings),
            }
            if rec["ambig"]:
                pm_meta["ambiguous_dnr"] = True
            msgs = [NormalizedMessage(role="system", content=clean_text)] if clean_text else []
            out.append(
                NormalizedConversation(
                    id=f"claude-project-memory::{puuid}",
                    source="claude",
                    title=title,
                    created_at="",
                    updated_at="",
                    kind="native_memory",
                    messages=msgs,
                    do_not_remember=bool(rec["dnr"]),
                    metadata=pm_meta,
                )
            )
        if conv_mem_parts:
            out.insert(
                0,
                NormalizedConversation(
                    id="claude-native-memory",
                    source="claude",
                    title="Claude Native Memory",
                    created_at="",
                    updated_at="",
                    kind="native_memory",
                    messages=[
                        NormalizedMessage(role="system", content="\n\n".join(conv_mem_parts))
                    ],
                    metadata={
                        "source_file": primary_file,
                        "tags": ["claude-native-memory"],
                        "parse_warnings": mem_warnings,
                    },
                ),
            )
        if dnr_conv_mem_parts:
            dnr_mem_meta: dict = {
                "source_file": primary_file,
                "tags": ["claude-native-memory"],
                "parse_warnings": mem_warnings,
            }
            if dnr_conv_mem_ambig:
                dnr_mem_meta["ambiguous_dnr"] = True
            out.append(
                NormalizedConversation(
                    id="claude-native-memory-dnr",
                    source="claude",
                    title="Claude Native Memory",
                    created_at="",
                    updated_at="",
                    kind="native_memory",
                    messages=[
                        NormalizedMessage(role="system", content="\n\n".join(dnr_conv_mem_parts))
                    ],
                    do_not_remember=True,
                    metadata=dnr_mem_meta,
                )
            )
        elif not conv_mem_parts and mem_warnings:
            out.append(
                NormalizedConversation(
                    id="claude-native-memory-drift",
                    source="claude",
                    title="Claude Native Memory (format drift)",
                    created_at="",
                    updated_at="",
                    kind="native_memory",
                    messages=[],
                    metadata={
                        "source_file": primary_file,
                        "parse_warnings": mem_warnings,
                    },
                )
            )
        return out

    def _parse_projects(
        self,
        ar: Archive,
        *,
        dnr_project_uuids_out: set[str] | None = None,
        ambig_project_uuids_out: set[str] | None = None,
    ) -> list[NormalizedConversation]:
        out: list[NormalizedConversation] = []
        names = ar.find_under_dir("projects", "*.json") or ar.find("projects.json")
        for name in names:
            try:
                data = ar.read_json(name)
            except Exception as exc:  # noqa: BLE001
                out.append(self._error_stub(name, exc))
                continue
            projects = data if isinstance(data, list) else [data]
            for p in projects:
                if not isinstance(p, dict):
                    continue
                try:
                    proj_dnr, proj_ambig = parse_dnr_flag(p)
                    puuid = str(p.get("uuid") or "").strip() or None
                    if puuid:
                        if proj_dnr and dnr_project_uuids_out is not None:
                            dnr_project_uuids_out.add(puuid)
                        if proj_ambig and ambig_project_uuids_out is not None:
                            ambig_project_uuids_out.add(puuid)
                    if p.get("is_starter_project"):
                        continue
                    pname = str(p.get("name") or "Project")
                    description = str(p.get("description") or "").strip()
                    template = str(
                        p.get("prompt_template") or p.get("custom_instructions") or ""
                    ).strip()
                    raw_docs = p.get("docs")
                    docs = [
                        d
                        for d in (raw_docs if isinstance(raw_docs, list) else [])
                        if isinstance(d, dict)
                        and isinstance(d.get("content"), str)
                        and d["content"]
                    ]

                    if template or description or docs:
                        is_placeholder = False
                        if description and template:
                            proj_body = f"{description}\n\n## Prompt Template\n\n{template}"
                        elif template:
                            proj_body = template
                        elif description:
                            proj_body = description
                        else:
                            proj_body = f"Claude project: {pname}"
                            is_placeholder = True
                        pmeta: dict = {"source_file": name, "project": pname}
                        if puuid:
                            pmeta["project_uuid"] = puuid
                        if description:
                            pmeta["description"] = description
                        if is_placeholder:
                            pmeta["is_placeholder_stub"] = True
                        if proj_ambig:
                            pmeta["ambiguous_dnr"] = True
                        proj_key = (
                            puuid
                            if puuid
                            else hashlib.sha256(f"project|{name}|{pname}".encode()).hexdigest()[:16]
                        )
                        out.append(
                            NormalizedConversation(
                                id=f"project::{proj_key}",
                                source="claude",
                                title=pname if not template else f"{pname} (project)",
                                created_at=normalize_iso(p.get("created_at")) or "",
                                updated_at=normalize_iso(p.get("updated_at")) or "",
                                kind="project",
                                messages=[NormalizedMessage(role="system", content=proj_body)],
                                do_not_remember=proj_dnr,
                                metadata=pmeta,
                            )
                        )
                    for idx_doc, doc in enumerate(docs):
                        doc_dnr, doc_ambig = parse_dnr_flag(doc)
                        eff_doc_dnr = proj_dnr or doc_dnr
                        eff_doc_ambig = proj_ambig or doc_ambig
                        raw_doc_uuid = doc.get("uuid")
                        doc_key = (
                            str(raw_doc_uuid).strip()
                            if isinstance(raw_doc_uuid, str) and raw_doc_uuid.strip()
                            else f"{proj_key}-{idx_doc}"
                        )
                        dmeta: dict = {
                            "source_file": name,
                            "project": pname,
                            "filename": str(doc.get("filename") or "doc"),
                        }
                        if puuid:
                            dmeta["project_uuid"] = puuid
                        if eff_doc_ambig:
                            dmeta["ambiguous_dnr"] = True
                        out.append(
                            NormalizedConversation(
                                id=f"projectdoc::{doc_key}",
                                source="claude",
                                title=f"{pname}: {doc.get('filename', 'doc')}",
                                created_at=normalize_iso(doc.get("created_at")) or "",
                                updated_at="",
                                kind="project_doc",
                                messages=[NormalizedMessage(role="system", content=doc["content"])],
                                do_not_remember=eff_doc_dnr,
                                metadata=dmeta,
                            )
                        )
                except Exception as exc:  # noqa: BLE001
                    out.append(self._record_error_stub(name, exc))
        return out

    @staticmethod
    def _error_stub(name, exc) -> NormalizedConversation:
        err_kind = "too_large" if isinstance(exc, FileTooLargeError) else "corrupt"
        return NormalizedConversation(
            id=f"parse-error::{name}",
            source="claude",
            title="(unparseable file)",
            created_at="",
            updated_at="",
            metadata={
                "source_file": name,
                "shard_error_kind": err_kind,
                "shard_error_detail": type(exc).__name__,
                "parse_warnings": [f"parse error ({err_kind}): {exc}"],
            },
        )

    @staticmethod
    def _record_error_stub(name, exc) -> NormalizedConversation:
        return NormalizedConversation(
            id=f"record-parse-error::{name}",
            source="claude",
            title="(unparseable record)",
            created_at="",
            updated_at="",
            metadata={
                "source_file": name,
                "parse_warnings": [f"record parse error: {type(exc).__name__}"],
            },
        )


def _flatten_structured_memory(obj: object) -> str:
    """Best-effort text extraction if Claude memories.json shifts to structured dict/list format."""
    parts: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, str) and v.strip():
                parts.append(f"## {k}\n\n{v.strip()}")
            elif isinstance(v, (dict, list)):
                sub = _flatten_structured_memory(v)
                if sub:
                    parts.append(sub)
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, str) and item.strip():
                parts.append(item.strip())
            elif isinstance(item, dict):
                label = item.get("path") or item.get("title") or item.get("name")
                body = item.get("content") or item.get("text") or item.get("memory")
                if isinstance(body, str) and body.strip():
                    parts.append(f"## {label}\n\n{body.strip()}" if label else body.strip())
    return "\n\n".join(parts)


def _anon_id(prefix: str, title: str, first_body: str) -> str:
    digest = hashlib.sha256(f"{prefix}|{title}|{first_body[:500]}".encode()).hexdigest()[:16]
    return f"{prefix}-anon-{digest}"
