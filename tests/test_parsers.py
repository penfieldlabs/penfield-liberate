"""Parser + detection tests against synthetic fixtures mirroring real export shapes."""

from __future__ import annotations

import json
import re

import pytest

from liberate.cli import main
from liberate.inspect_cmd import inspect_export
from liberate.parsers.chatgpt import ChatGPTParser, _guess_leaf
from liberate.parsers.claude import ClaudeParser
from liberate.parsers.registry import detect_and_parse, detect_parser


# -- ChatGPT ----------------------------------------------------------
def test_chatgpt_detect(chatgpt_export):
    assert ChatGPTParser.detect(chatgpt_export) is True
    assert ClaudeParser.detect(chatgpt_export) is False


def test_chatgpt_parse_basic(chatgpt_export):
    convs = ChatGPTParser().parse(chatgpt_export)
    by_id = {c.id: c for c in convs}
    c1 = by_id["c1"]
    assert c1.source == "chatgpt"
    assert c1.message_count == 2
    assert c1.messages[0].role == "user"
    assert c1.created_at.endswith("Z")
    assert c1.model == "gpt-4o"
    assert c1.metadata["feedback"]["thumbs_up"] is True


def test_chatgpt_do_not_remember_flag(chatgpt_export):
    by_id = {c.id: c for c in ChatGPTParser().parse(chatgpt_export)}
    assert by_id["c2"].do_not_remember is True


def test_chatgpt_thoughts_have_no_parts(chatgpt_export):
    by_id = {c.id: c for c in ChatGPTParser().parse(chatgpt_export)}
    c3 = by_id["c3"]
    assert c3.metadata["has_reasoning"] is True
    assert any(m.is_reasoning for m in c3.messages)


def test_chatgpt_custom_instructions(chatgpt_export):
    convs = ChatGPTParser().parse(chatgpt_export)
    ci = [c for c in convs if c.kind == "custom_instructions"]
    assert len(ci) == 1
    assert "concise" in ci[0].messages[0].content.lower()


# -- Claude -----------------------------------------------------------
def test_claude_detect(claude_export):
    assert ClaudeParser.detect(claude_export) is True
    assert ChatGPTParser.detect(claude_export) is False


def test_claude_artifact_filesystem_replay(claude_export):
    by_id = {c.id: c for c in ClaudeParser().parse(claude_export)}
    cc1 = by_id["cc1"]
    assert cc1.summary == "made app.py"
    assert cc1.model is None
    arts = {a.title: a for a in cc1.artifacts}
    assert "app.py" in arts
    assert arts["app.py"].content == "print(2)"  # create_file then str_replace applied
    assert cc1.metadata["has_reasoning"] is True  # thinking block


def test_claude_body_from_text_field(claude_export):
    by_id = {c.id: c for c in ClaudeParser().parse(claude_export)}
    cc1 = by_id["cc1"]
    bodies = [m.content for m in cc1.messages]
    assert "build a file" in bodies
    assert "done" in bodies


def test_claude_branch_picks_latest_leaf(claude_export):
    by_id = {c.id: c for c in ClaudeParser().parse(claude_export)}
    cc2 = by_id["cc2"]
    texts = [m.content for m in cc2.messages]
    assert "new branch" in texts
    assert "old branch" not in texts  # latest-timestamp leaf wins


def test_claude_native_memory_blob(claude_export):
    convs = ClaudeParser().parse(claude_export)
    mem = [c for c in convs if c.kind == "native_memory"]
    assert len(mem) == 1
    assert "brevity" in mem[0].messages[0].content


def test_claude_projects_dir_and_starter_filter(claude_export):
    convs = ClaudeParser().parse(claude_export)
    projects = [c for c in convs if c.kind == "project"]
    docs = [c for c in convs if c.kind == "project_doc"]
    assert len(projects) == 1  # starter project filtered out
    assert projects[0].messages[0].content == "Be concise."
    assert len(docs) == 1


# -- registry ---------------------------------------------------------
def test_registry_autodetect(chatgpt_export, claude_export):
    assert detect_parser(chatgpt_export).source == "chatgpt"
    assert detect_parser(claude_export).source == "claude"
    assert len(detect_and_parse(claude_export, "claude")) >= 1


def test_registry_unknown(tmp_path):
    (tmp_path / "junk.txt").write_text("nope")
    import pytest

    with pytest.raises(ValueError):
        detect_parser(tmp_path)


def _cg_conv_turns(
    cid: str, title: str, msgs: list[tuple[str, str]], *, updated: float = 1700000100.0
):
    nodes: dict[str, dict] = {
        "root": {"id": "root", "parent": None, "children": ["m0"], "message": None}
    }
    prev = "root"
    for i, (role, text) in enumerate(msgs):
        nid = f"m{i}"
        nxt = [f"m{i + 1}"] if i + 1 < len(msgs) else []
        nodes[nid] = {
            "id": nid,
            "parent": prev,
            "children": nxt,
            "message": {
                "id": nid,
                "author": {"role": role},
                "create_time": 1700000000.0 + i,
                "content": {"content_type": "text", "parts": [text]},
                "metadata": {},
            },
        }
        prev = nid
    return {
        "id": cid,
        "title": title,
        "create_time": 1700000000.0,
        "update_time": updated,
        "current_node": prev,
        "mapping": nodes,
    }


def _cl_conv(
    cid: str,
    title: str,
    msgs: list[tuple[str, str]],
    *,
    updated_at: str = "2026-01-01T00:00:10Z",
) -> dict:
    return {
        "uuid": cid,
        "name": title,
        "created_at": "2026-01-01T00:00:00Z",
        "updated_at": updated_at,
        "chat_messages": [
            {
                "uuid": f"{cid}-m{i}",
                "parent_message_uuid": None if i == 0 else f"{cid}-m{i - 1}",
                "sender": "human" if role == "user" else "assistant",
                "text": text,
                "created_at": f"2026-01-01T00:00:{i + 1:02d}Z",
            }
            for i, (role, text) in enumerate(msgs)
        ],
    }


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


def test_split_claude_exports_read_all_shards_and_empty_export_exits_nonzero(tmp_path):
    # Split Claude export with ONLY conversations-000.json + conversations-001.json
    cl_split = tmp_path / "claude_split"
    cl_split.mkdir()
    (cl_split / "conversations-000.json").write_text(
        json.dumps(
            [_cl_conv("cl-1", "First Shard Chat", [("user", "hi"), ("assistant", "hello")])]
        ),
        encoding="utf-8",
    )
    (cl_split / "conversations-001.json").write_text(
        json.dumps(
            [_cl_conv("cl-2", "Second Shard Chat", [("user", "yo"), ("assistant", "hey there")])]
        ),
        encoding="utf-8",
    )
    out_split = tmp_path / "out_split"
    assert main(["export", str(cl_split), "-o", str(out_split)]) == 0
    md_files = sorted((out_split / "vault" / "conversations" / "claude").glob("*.md"))
    assert len(md_files) == 2

    # Mixed conversations.json + conversations-000.json
    cl_mixed = tmp_path / "claude_mixed"
    cl_mixed.mkdir()
    (cl_mixed / "conversations.json").write_text(
        json.dumps([_cl_conv("cl-a", "Root Chat", [("user", "root"), ("assistant", "ok")])]),
        encoding="utf-8",
    )
    (cl_mixed / "conversations-000.json").write_text(
        json.dumps([_cl_conv("cl-b", "Shard Chat", [("user", "shard"), ("assistant", "ok")])]),
        encoding="utf-8",
    )
    parsed = detect_and_parse(cl_mixed)
    assert sorted(c.id for c in parsed if c.kind == "conversation") == ["cl-a", "cl-b"]

    # Recognized format with 0 total input records MUST exit non-zero!
    cl_empty = tmp_path / "claude_empty"
    cl_empty.mkdir()
    (cl_empty / "conversations.json").write_text("[]", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        main(["export", "--claude-export", str(cl_empty), "-o", str(tmp_path / "out_empty")])
    assert "0 conversations" in str(exc.value)


def test_duplicate_conversations_newest_wins_tie_more_messages_and_totals(tmp_path, capsys):
    src = tmp_path / "cg_dups"
    src.mkdir()
    # Position A: root older, shard newer -> shard newer MUST win!
    shard_newer_old = _cg_conv_turns(
        "c-shard-newer",
        "Shard Newer Chat",
        [("user", "old prompt"), ("assistant", "SHARD_NEWER_OLD_LOSES")],
        updated=1700000100.0,
    )
    shard_newer_new = _cg_conv_turns(
        "c-shard-newer",
        "Shard Newer Chat",
        [("user", "new prompt"), ("assistant", "SHARD_NEWER_WINS")],
        updated=1700009999.0,
    )
    # Position B: root newer, shard older -> root newer MUST win!
    root_newer_new = _cg_conv_turns(
        "c-root-newer",
        "Root Newer Chat",
        [("user", "fresh root"), ("assistant", "ROOT_NEWER_WINS")],
        updated=1700008888.0,
    )
    root_newer_old = _cg_conv_turns(
        "c-root-newer",
        "Root Newer Chat",
        [("user", "stale shard"), ("assistant", "ROOT_NEWER_OLD_LOSES")],
        updated=1700000200.0,
    )
    # Same update_time tie -> more messages MUST win!
    tie_short = _cg_conv_turns(
        "c-tie",
        "Tied Chat",
        [("user", "short only")],
        updated=1700005000.0,
    )
    tie_long = _cg_conv_turns(
        "c-tie",
        "Tied Chat",
        [("user", "short only"), ("assistant", "TIE_LONGER_MESSAGE_WINS")],
        updated=1700005000.0,
    )
    (src / "conversations.json").write_text(
        json.dumps([shard_newer_old, root_newer_new, tie_short]), encoding="utf-8"
    )
    (src / "conversations-000.json").write_text(
        json.dumps([shard_newer_new, root_newer_old, tie_long]), encoding="utf-8"
    )

    out = tmp_path / "out_dups"
    assert main(["export", str(src), "-o", str(out)]) == 0
    err = capsys.readouterr().err

    conv_dir = out / "vault" / "conversations" / "chatgpt"
    texts = "\n".join(p.read_text(encoding="utf-8") for p in conv_dir.glob("*.md"))
    assert "SHARD_NEWER_WINS" in texts
    assert "SHARD_NEWER_OLD_LOSES" not in texts
    assert "ROOT_NEWER_WINS" in texts
    assert "ROOT_NEWER_OLD_LOSES" not in texts
    assert "TIE_LONGER_MESSAGE_WINS" in texts

    # Totals line must explicitly report duplicates and reconcile: 6 = 3 + 0 + 3 + 0
    m = re.search(
        r"Totals: input (\d+) = written (\d+) \+ excluded (\d+) "
        r".*?\+ duplicates (\d+) \+ failed (\d+)\.",
        err,
    )
    assert m is not None, f"Missing reconciled duplicates in Totals:\n{err}"
    n_in, n_wr, n_ex, n_dup, n_fl = (int(x) for x in m.groups())
    assert (n_in, n_wr, n_ex, n_dup, n_fl) == (6, 3, 0, 3, 0)
    assert n_in == n_wr + n_ex + n_dup + n_fl


def test_canvas_full_rewrite_and_no_literal_code_corruption(tmp_path, capsys):
    src = tmp_path / "cg"
    src.mkdir()

    # Conv 1: full rewrite via `.*` replaces VERSION ONE -> VERSION TWO FINAL
    # Conv 2: document containing `grep "a.*b" file` updated via `.*` becomes NEW FULL FILE cleanly
    # Conv 3: genuinely unsafe regex `(a+)+` present literally in code MUST NOT corrupt via literal
    #         fallback, MUST mark artifact incomplete, and MUST print CLI warning!
    convs = [
        _cg_conv(
            "c-full",
            "Canvas Rewrite",
            [
                _cg_msg("u1", "root", "user", "Write a doc", ts=1.0),
                _cg_msg(
                    "a1",
                    "u1",
                    "assistant",
                    "",
                    ct="code",
                    ts=2.0,
                    recipient="canmore.create_textdoc",
                    extra_content={
                        "text": json.dumps(
                            {"name": "Draft", "type": "document", "content": "VERSION ONE"}
                        )
                    },
                ),
                _cg_msg(
                    "a2",
                    "a1",
                    "assistant",
                    "",
                    ct="code",
                    ts=3.0,
                    recipient="canmore.update_textdoc",
                    extra_content={
                        "text": json.dumps(
                            {"updates": [{"pattern": ".*", "replacement": "VERSION TWO FINAL"}]}
                        )
                    },
                ),
            ],
        ),
        _cg_conv(
            "c-code",
            "Canvas Code Safety",
            [
                _cg_msg("u1", "root", "user", "Write grep command", ts=1.0),
                _cg_msg(
                    "a1",
                    "u1",
                    "assistant",
                    "",
                    ct="code",
                    ts=2.0,
                    recipient="canmore.create_textdoc",
                    extra_content={
                        "text": json.dumps(
                            {"name": "script.sh", "type": "code/sh", "content": 'grep "a.*b" file'}
                        )
                    },
                ),
                _cg_msg(
                    "a2",
                    "a1",
                    "assistant",
                    "",
                    ct="code",
                    ts=3.0,
                    recipient="canmore.update_textdoc",
                    extra_content={
                        "text": json.dumps(
                            {"updates": [{"pattern": ".*", "replacement": "NEW FULL FILE"}]}
                        )
                    },
                ),
            ],
        ),
        _cg_conv(
            "c-unsafe",
            "Canvas Unsafe Regex",
            [
                _cg_msg("u1", "root", "user", "Regex notes", ts=1.0),
                _cg_msg(
                    "a1",
                    "u1",
                    "assistant",
                    "",
                    ct="code",
                    ts=2.0,
                    recipient="canmore.create_textdoc",
                    extra_content={
                        "text": json.dumps(
                            {"name": "regex.txt", "type": "text", "content": "example (a+)+ here"}
                        )
                    },
                ),
                _cg_msg(
                    "a2",
                    "a1",
                    "assistant",
                    "",
                    ct="code",
                    ts=3.0,
                    recipient="canmore.update_textdoc",
                    extra_content={
                        "text": json.dumps(
                            {"updates": [{"pattern": "(a+)+", "replacement": "CORRUPTED"}]}
                        )
                    },
                ),
            ],
        ),
    ]
    (src / "conversations-000.json").write_text(json.dumps(convs), encoding="utf-8")

    out = tmp_path / "out"
    rc = main(["export", str(src), "-o", str(out)])
    assert rc == 0
    err = capsys.readouterr().err
    assert "Canvas update(s) were skipped" in err

    art_texts = {
        p.name: p.read_text(encoding="utf-8") for p in (out / "vault" / "artifacts").glob("*.md")
    }
    draft_note = next(t for k, t in art_texts.items() if "draft" in k)
    assert "VERSION TWO FINAL" in draft_note
    assert "VERSION ONE" not in draft_note
    assert "Incomplete Canvas artifact" not in draft_note

    script_note = next(t for k, t in art_texts.items() if "script" in k)
    assert "NEW FULL FILE" in script_note
    assert "aNEW FULL FILEb" not in script_note

    unsafe_note = next(t for k, t in art_texts.items() if "regex" in k)
    assert "example (a+)+ here" in unsafe_note
    assert "CORRUPTED" not in unsafe_note
    assert "incomplete: true" in unsafe_note
    assert "Incomplete Canvas artifact" in unsafe_note


def test_missing_current_node_fallback_and_totals_reconciliation(tmp_path, capsys):
    src = tmp_path / "cg_curr"
    src.mkdir()
    convs = [
        _cg_conv(
            "c-recovered",
            "Recovered Chat",
            [
                _cg_msg("u1", "root", "user", "Hello recovered", ts=1.0),
                _cg_msg("a1", "u1", "assistant", "Hi back", ts=2.0),
            ],
            current_node="missing-node-id-999",
        ),
        {
            "id": "c-unrecoverable",
            "title": "Broken Tree",
            "create_time": 1.0,
            "update_time": 2.0,
            "current_node": "missing-node-id-404",
            "mapping": {},
        },
        _cg_conv(
            "c-dnr",
            "Secret DNR",
            [_cg_msg("u1", "root", "user", "Secret", ts=1.0)],
            extra={"is_do_not_remember": True},
        ),
    ]
    (src / "conversations-000.json").write_text(json.dumps(convs), encoding="utf-8")

    out = tmp_path / "out"
    rc = main(["export", str(src), "-o", str(out)])
    assert rc == 0
    err = capsys.readouterr().err

    # Recovered conversation MUST be written; broken tree yields an unparseable diagnostic stub
    conv_files = sorted((out / "vault" / "conversations" / "chatgpt").glob("*.md"))
    recovered = [p for p in conv_files if not p.name.startswith("unparseable-")]
    stubs = [p for p in conv_files if p.name.startswith("unparseable-")]
    assert len(recovered) == 1
    assert len(stubs) == 1
    assert "Hello recovered" in recovered[0].read_text(encoding="utf-8")

    # Totals line must reconcile exactly: input 3 = written 1 + excluded 1 + failed 1
    m = re.search(
        r"Totals: input (\d+) = written (\d+) \+ excluded (\d+) .*?\+ failed (\d+)\.",
        err,
    )
    assert m is not None, f"Missing Totals reconciliation line in stderr:\n{err}"
    n_in, n_wr, n_ex, n_fl = (int(x) for x in m.groups())
    assert n_in == n_wr + n_ex + n_fl
    assert (n_in, n_wr, n_ex, n_fl) == (3, 1, 1, 1)


def test_reads_both_conversations_json_and_sharded_files_deduped(tmp_path):
    src = tmp_path / "mixed_shards"
    src.mkdir()
    c1 = _cg_conv("c1", "Only Unsharded", [_cg_msg("u1", "root", "user", "from unsharded")])
    c2 = _cg_conv("c2", "Shared Duplicate", [_cg_msg("u1", "root", "user", "duplicate")])
    c3 = _cg_conv("c3", "Only Sharded", [_cg_msg("u1", "root", "user", "from sharded")])
    (src / "conversations.json").write_text(json.dumps([c1, c2]), encoding="utf-8")
    (src / "conversations-000.json").write_text(json.dumps([c2, c3]), encoding="utf-8")

    parsed = detect_and_parse(src)
    ids = [c.id for c in parsed if c.kind == "conversation"]
    assert sorted(ids) == ["c1", "c2", "c3"]


def test_group_chat_label_and_extraction_exclusion_by_default(tmp_path):
    src = tmp_path / "cg_gc"
    src.mkdir()
    conv = _cg_conv(
        "c-solo",
        "Solo Chat",
        [
            _cg_msg(
                "u1",
                "root",
                "user",
                "My strong preference is Vim keybindings everywhere in my editor and shell. " * 4,
                ts=1.0,
            ),
            _cg_msg(
                "a1",
                "u1",
                "assistant",
                "Noted — configuring Neovim, tmux, and zsh vi-mode keeps workflows consistent. "
                * 4,
                ts=2.0,
            ),
            _cg_msg("u2", "a1", "user", "Also always use 4-space indentation for Python.", ts=3.0),
            _cg_msg(
                "a2", "u2", "assistant", "Recorded 4-space Python formatting preference.", ts=4.0
            ),
        ],
    )
    (src / "conversations-000.json").write_text(json.dumps([conv]), encoding="utf-8")
    (src / "group_chats.json").write_text(
        json.dumps(
            {
                "chats": [
                    {
                        "id": "gc-1",
                        "name": "Team Standup",
                        "created_at": "2026-01-01T00:00:00Z",
                        "messages": [
                            {
                                "role": "user",
                                "text": (
                                    "Teammate says we should migrate the ingestion service to Rust "
                                    "for predictable tail latency and lower memory overhead. " * 4
                                ),
                            },
                            {
                                "role": "assistant",
                                "text": (
                                    "Here is a phased Rust migration checklist covering FFI "
                                    "boundaries, benchmarking, and rollback criteria. " * 4
                                ),
                            },
                            {
                                "role": "user",
                                "text": "Another teammate prefers Go for faster onboarding.",
                            },
                            {
                                "role": "assistant",
                                "text": "Both trade-offs are summarized in the comparison table.",
                            },
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    # Default inspect excludes group chat from distillation, keeps it in local archive
    summary_def = inspect_export(src)
    assert summary_def["archived_conversations"] == 2
    assert summary_def["distill_conversations"] == 1

    # Opt-in includes group chat in distillation
    summary_opt = inspect_export(src, include_group_chats=True)
    assert summary_opt["distill_conversations"] == 2

    # Export renders non-assistant group turns as Participant (author not in export)
    out = tmp_path / "out_gc"
    assert main(["export", str(src), "-o", str(out), "--skill"]) == 0
    gc_note = next(
        p
        for p in (out / "vault" / "conversations" / "chatgpt").glob("*.md")
        if "team-standup" in p.name
    ).read_text(encoding="utf-8")
    assert "**Participant (author not in export):** Teammate says" in gc_note
    assert "**User:**" not in gc_note

    # Skill batch stages only solo chat (not group chat) by default
    batch_text = "\n".join(
        p.read_text(encoding="utf-8") for p in (out / "staging" / "batches").glob("*.md")
    )
    assert "Solo Chat" in batch_text
    assert "Team Standup" not in batch_text


def test_detect_multipart_exports_when_first_conversations_file_is_empty(tmp_path):
    # Claude: part1/conversations.json is [], part2/conversations.json has chat_messages
    cl_dir = tmp_path / "claude_multi"
    (cl_dir / "part1").mkdir(parents=True)
    (cl_dir / "part2").mkdir(parents=True)
    (cl_dir / "part1" / "conversations.json").write_text("[]", encoding="utf-8")
    (cl_dir / "part2" / "conversations.json").write_text(
        json.dumps(
            [
                {
                    "uuid": "cl-1",
                    "name": "Part 2 Chat",
                    "created_at": "2026-01-01T00:00:00Z",
                    "updated_at": "2026-01-01T00:00:00Z",
                    "chat_messages": [
                        {
                            "uuid": "m1",
                            "sender": "human",
                            "text": "Hello from part 2",
                            "content": [],
                        }
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    assert detect_parser(cl_dir).source == "claude"

    # ChatGPT: conversations-000.json is [], conversations-001.json has mapping
    cg_dir = tmp_path / "cg_multi"
    cg_dir.mkdir()
    (cg_dir / "conversations-000.json").write_text("[]", encoding="utf-8")
    (cg_dir / "conversations-001.json").write_text(
        json.dumps([_cg_conv("c-1", "Second Shard", [_cg_msg("u1", "root", "user", "hi")])]),
        encoding="utf-8",
    )
    assert detect_parser(cg_dir).source == "chatgpt"


def test_chatgpt_voice_transcript_and_nested_audio_pointer(tmp_path):
    src = tmp_path / "cg_voice"
    src.mkdir()
    (src / "conversation_asset_file_names.json").write_text(
        json.dumps({"file-voice-999": "morning_voice_memo.m4a"}),
        encoding="utf-8",
    )
    av_pointer_type = "real_time_user_audio_video_asset_pointer"
    (src / "conversations-000.json").write_text(
        json.dumps(
            [
                {
                    "id": "voice-conv-1",
                    "title": "Voice Note Session",
                    "create_time": 1712000000.0,
                    "update_time": 1712000100.0,
                    "current_node": "a1",
                    "mapping": {
                        "root": {"id": "root", "parent": None, "children": ["u1"], "message": None},
                        "u1": {
                            "id": "u1",
                            "parent": "root",
                            "children": ["a1"],
                            "message": {
                                "author": {"role": "user"},
                                "create_time": 1712000010.0,
                                "weight": 1.0,
                                "recipient": "all",
                                "content": {
                                    "content_type": "multimodal_text",
                                    "parts": [
                                        {
                                            "content_type": "audio_transcription",
                                            "text": "Let us standardize on Postgres for billing.",
                                        },
                                        {
                                            "content_type": av_pointer_type,
                                            "audio_asset_pointer": {
                                                "content_type": "audio_asset_pointer",
                                                "asset_pointer": "sediment://file-voice-999",
                                            },
                                        },
                                    ],
                                },
                            },
                        },
                        "a1": {
                            "id": "a1",
                            "parent": "u1",
                            "children": [],
                            "message": {
                                "author": {"role": "assistant"},
                                "create_time": 1712000020.0,
                                "weight": 1.0,
                                "recipient": "all",
                                "content": {
                                    "content_type": "text",
                                    "parts": ["Agreed, Postgres gives ACID transactions."],
                                },
                            },
                        },
                    },
                }
            ]
        ),
        encoding="utf-8",
    )

    convs = ChatGPTParser().parse(src)
    assert len(convs) == 1
    conv = convs[0]
    assert "standardize on Postgres for billing" in conv.messages[0].content
    # Nested pointer extracted & resolved via conversation_asset_file_names.json (never "asset"!)
    assert len(conv.attachments) == 1
    att = conv.attachments[0]
    assert att.original_path == "sediment://file-voice-999"
    assert att.filename == "morning_voice_memo.m4a"
    assert att.filename != "asset"


def test_claude_design_chat_attachments_and_tool_call(tmp_path):
    src = tmp_path / "cl_design"
    (src / "design_chats").mkdir(parents=True)
    (src / "conversations.json").write_text("[]", encoding="utf-8")
    large_svg = "<svg>" + ("<rect width='10' height='10'/>" * 30) + "</svg>"
    (src / "design_chats" / "00000000-0000-4000-8000-000000000010.json").write_text(
        json.dumps(
            [
                {
                    "uuid": "dc-1",
                    "title": "Design System Mockup",
                    "created_at": "2026-04-01T10:00:00Z",
                    "updated_at": "2026-04-01T10:05:00Z",
                    "messages": [
                        {
                            "role": "user",
                            "content": {
                                "content": "Review the attached spec.",
                                "attachments": [
                                    {
                                        "id": "att-1",
                                        "name": "tokens.json",
                                        "type": "application/json",
                                        "content": '{"primary": "#0055ff"}',
                                    }
                                ],
                                "contentBlocks": [
                                    {
                                        "type": "toolCall",
                                        "toolCall": {
                                            "name": "render_svg",
                                            "input": {"title": "Hero Icon", "content": large_svg},
                                        },
                                    },
                                    {
                                        "type": "toolCall",
                                        "toolCall": {"name": "noop", "input": "non-dict-safe"},
                                    },
                                ],
                            },
                        }
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )

    convs = ClaudeParser().parse(src)
    dc = next(c for c in convs if c.id == "dc-1")
    assert len(dc.attachments) == 1
    assert dc.attachments[0].filename == "tokens.json"
    assert dc.attachments[0].file_type == "application/json"
    assert dc.attachments[0].extracted_text == '{"primary": "#0055ff"}'
    assert len(dc.artifacts) == 1
    assert dc.artifacts[0].title == "Hero Icon"


def test_claude_placeholder_files_v2_artifacts_projects_roots_and_memories(tmp_path):
    src = tmp_path / "claude_hardened"
    (src / "projects").mkdir(parents=True)
    (src / "conversations.json").write_text(
        json.dumps(
            [
                {
                    "uuid": "c-hard-1",
                    "name": "Hardened Claude Chat",
                    "created_at": "2026-04-01T10:00:00Z",
                    "updated_at": "2026-04-01T10:10:00Z",
                    "chat_messages": [
                        # Competing null-parent root #1 (older branch — should lose!)
                        {
                            "uuid": "m-old-root",
                            "parent_message_uuid": None,
                            "sender": "human",
                            "text": "Old discarded prompt.",
                            "created_at": "2026-04-01T10:00:01Z",
                        },
                        # Competing null-parent root #2 (newer branch — should win!)
                        {
                            "uuid": "m-new-root",
                            "parent_message_uuid": None,
                            "sender": "human",
                            "text": "This block is not supported on your current device yet.",
                            "content": [
                                {"type": "text", "text": "Build the billing service in Python."}
                            ],
                            "files_v2": [
                                {
                                    "file_name": "schema_v2.sql",
                                    "file_uuid": "fv2-123",
                                    "file_kind": "document",
                                }
                            ],
                            "created_at": "2026-04-01T10:01:00Z",
                        },
                        {
                            "uuid": "m-asst-1",
                            "parent_message_uuid": "m-new-root",
                            "sender": "assistant",
                            "text": "Short",
                            "content": [
                                {
                                    "type": "text",
                                    "text": (
                                        "Here is the full detailed billing service architecture "
                                        "that was truncated in the top-level text field."
                                    ),
                                },
                                {
                                    "type": "tool_use",
                                    "name": "make_artifact",
                                    "input": {
                                        "id": "art-billing",
                                        "command": "create",
                                        "title": "Billing Module",
                                        "language": "python",
                                        "content": "def charge():\n    return 'sqlite'\n",
                                    },
                                },
                                {
                                    "type": "tool_use",
                                    "name": "make_artifact",
                                    "input": {
                                        "id": "art-billing",
                                        "command": "update",
                                        "old_str": "'sqlite'",
                                        "new_str": "'postgres'",
                                    },
                                },
                            ],
                            "created_at": "2026-04-01T10:02:00Z",
                        },
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    # Project using custom_instructions fallback instead of prompt_template
    (src / "projects" / "p1.json").write_text(
        json.dumps(
            {
                "uuid": "proj-1",
                "name": "Billing Core",
                "custom_instructions": "Always prefer Postgres with strict transactions.",
            }
        ),
        encoding="utf-8",
    )
    # Structured dict memory in memories.json -> best-effort extract + FORMAT_DRIFT warning
    (src / "memories.json").write_text(
        json.dumps(
            [
                {
                    "conversations_memory": {
                        "/profile.md": "Staff backend engineer using Python and Rust."
                    }
                }
            ]
        ),
        encoding="utf-8",
    )

    convs = ClaudeParser().parse(src)
    chat = next(c for c in convs if c.id == "c-hard-1")
    # Competing null-parent root resolved to newer branch
    assert len(chat.messages) == 2
    assert "Old discarded prompt" not in chat.messages[0].content
    # Placeholder replaced by content[] text block
    assert "Build the billing service in Python." in chat.messages[0].content
    # Truncated assistant text replaced by full content[] text block
    assert "truncated in the top-level text field" in chat.messages[1].content
    # files_v2 extracted
    assert any(
        a.filename == "schema_v2.sql" and a.original_path == "fv2-123" for a in chat.attachments
    )
    # Classic make_artifact create + update replayed with language preserved
    assert len(chat.artifacts) == 1
    assert chat.artifacts[0].title == "Billing Module"
    assert chat.artifacts[0].media_type == "python"
    assert "'postgres'" in chat.artifacts[0].content
    assert "'sqlite'" not in chat.artifacts[0].content

    # Project custom_instructions fallback
    proj = next(c for c in convs if c.kind == "project")
    assert "strict transactions" in proj.messages[0].content

    # Structured memories.json extracted AND flagged as FORMAT_DRIFT
    mem = next(c for c in convs if c.kind == "native_memory")
    assert "Python and Rust" in mem.messages[0].content
    assert any(
        "FORMAT_DRIFT memories.conversations_memory=dict" in w
        for w in mem.metadata["parse_warnings"]
    )


def test_chatgpt_content_types_filters_canvas_pua_gizmo_shards_leaf_and_group(tmp_path):
    src = tmp_path / "cg_hardened"
    src.mkdir()

    # export_manifest.json specifies shard 001 BEFORE shard 000!
    (src / "export_manifest.json").write_text(
        json.dumps({"shards": ["conversations-001.json", "conversations-000.json"]}),
        encoding="utf-8",
    )
    (src / "conversation_asset_file_names.json").write_text(
        json.dumps({"file-diagram-77": "architecture_v2.png"}),
        encoding="utf-8",
    )

    # Shard 001: conversation with all new content types, hidden/weight0/internal tool turns,
    # Canvas create + update, PUA citations, snorlax Project gizmo, and missing current_node.
    (src / "conversations-001.json").write_text(
        json.dumps(
            [
                {
                    "id": "cg-rich-1",
                    "title": "Project Snorlax Canvas Chat",
                    "create_time": 1712000000.0,
                    "update_time": 1712000500.0,
                    "gizmo_id": "g-p-proj123",
                    "gizmo_type": "snorlax",
                    "current_node": "n_final",
                    "mapping": {
                        "n0": {"id": "n0", "parent": None, "children": ["n_ci"], "message": None},
                        "n_ci": {
                            "id": "n_ci",
                            "parent": "n0",
                            "children": ["n_mem"],
                            "message": {
                                "author": {"role": "system"},
                                "weight": 0.0,
                                "metadata": {"is_visually_hidden_from_conversation": True},
                                "content": {
                                    "content_type": "user_editable_context",
                                    "user_profile": "Backend infra lead",
                                    "user_instructions": "Be concise",
                                },
                            },
                        },
                        "n_mem": {
                            "id": "n_mem",
                            "parent": "n_ci",
                            "children": ["n_hidden"],
                            "message": {
                                "author": {"role": "system"},
                                "weight": 0.0,
                                "metadata": {"is_visually_hidden_from_conversation": True},
                                "content": {
                                    "content_type": "model_editable_context",
                                    "model_set_context": "User runs Postgres 16 on Linux.",
                                },
                            },
                        },
                        "n_hidden": {
                            "id": "n_hidden",
                            "parent": "n_mem",
                            "children": ["n_u1"],
                            "message": {
                                "author": {"role": "assistant"},
                                "weight": 1.0,
                                "metadata": {"is_visually_hidden_from_conversation": True},
                                "content": {"content_type": "text", "parts": ["HIDDEN NOISE"]},
                            },
                        },
                        "n_u1": {
                            "id": "n_u1",
                            "parent": "n_hidden",
                            "children": ["n_tool_call"],
                            "message": {
                                "author": {"role": "user"},
                                "create_time": 1712000010.0,
                                "weight": 1.0,
                                "recipient": "all",
                                "metadata": {
                                    "attachments": [{"id": "file-service://file-diagram-77"}]
                                },
                                "content": {
                                    "content_type": "text",
                                    "parts": ["Check the diagram and build a script."],
                                },
                            },
                        },
                        "n_tool_call": {
                            "id": "n_tool_call",
                            "parent": "n_u1",
                            "children": ["n_exec"],
                            "message": {
                                "author": {"role": "assistant"},
                                "weight": 1.0,
                                "recipient": "web",
                                "content": {"content_type": "text", "parts": ["search('pg')"]},
                            },
                        },
                        "n_exec": {
                            "id": "n_exec",
                            "parent": "n_tool_call",
                            "children": ["n_quote"],
                            "message": {
                                "author": {"role": "tool"},
                                "weight": 1.0,
                                "content": {
                                    "content_type": "execution_output",
                                    "text": "rows=42",
                                },
                            },
                        },
                        "n_quote": {
                            "id": "n_quote",
                            "parent": "n_exec",
                            "children": ["n_canvas1"],
                            "message": {
                                "author": {"role": "tool"},
                                "weight": 1.0,
                                "content": {
                                    "content_type": "tether_quote",
                                    "title": "PG Docs",
                                    "url": "https://postgresql.org",
                                    "text": "MVCC overview",
                                },
                            },
                        },
                        "n_canvas1": {
                            "id": "n_canvas1",
                            "parent": "n_quote",
                            "children": ["n_canvas2"],
                            "message": {
                                "author": {"role": "assistant"},
                                "weight": 1.0,
                                "recipient": "canmore.create_textdoc",
                                "content": {
                                    "content_type": "code",
                                    "text": json.dumps(
                                        {
                                            "name": "migrate.py",
                                            "type": "code/python",
                                            "content": "DB = 'old'\n",
                                        }
                                    ),
                                },
                            },
                        },
                        "n_canvas2": {
                            "id": "n_canvas2",
                            "parent": "n_canvas1",
                            "children": ["n_final"],
                            "message": {
                                "author": {"role": "assistant"},
                                "weight": 1.0,
                                "recipient": "canmore.update_textdoc",
                                "content": {
                                    "content_type": "code",
                                    "text": json.dumps(
                                        {
                                            "updates": [
                                                {
                                                    "pattern": "old",
                                                    "replacement": "postgres16",
                                                    "multiple": False,
                                                }
                                            ]
                                        }
                                    ),
                                },
                            },
                        },
                        "n_final": {
                            "id": "n_final",
                            "parent": "n_canvas2",
                            "children": [],
                            "message": {
                                "author": {"role": "assistant"},
                                "create_time": 1712000050.0,
                                "weight": 1.0,
                                "recipient": "all",
                                "content": {
                                    "content_type": "text",
                                    "parts": [
                                        "Done!\ue200cite\ue202turn0search0\ue201 Ready\ue203."
                                    ],
                                },
                            },
                        },
                    },
                }
            ]
        ),
        encoding="utf-8",
    )

    # Shard 000: minimal conversation to prove shard order from export_manifest.json
    (src / "conversations-000.json").write_text(
        json.dumps(
            [
                {
                    "id": "cg-second-in-manifest",
                    "title": "Second Shard",
                    "create_time": 1712000000.0,
                    "update_time": 1712000010.0,
                    "current_node": "u1",
                    "mapping": {
                        "u1": {
                            "id": "u1",
                            "parent": None,
                            "children": [],
                            "message": {
                                "author": {"role": "user"},
                                "create_time": 1712000005.0,
                                "weight": 1.0,
                                "recipient": "all",
                                "content": {"content_type": "text", "parts": ["Hello shard 0"]},
                            },
                        }
                    },
                }
            ]
        ),
        encoding="utf-8",
    )

    # group_chats.json with message attachments & workspace metadata
    (src / "group_chats.json").write_text(
        json.dumps(
            {
                "chats": [
                    {
                        "id": "grp-1",
                        "name": "Infra War Room",
                        "workspace_id": "ws-42",
                        "workspace_name": "Core Platform",
                        "participants": ["u1", "u2", "u3"],
                        "messages": [
                            {
                                "role": "user",
                                "text": "Look at the diagram\ue200cite\ue202x\ue201.",
                                "attachments": [
                                    {"id": "file-diagram-77", "mime_type": "image/png"}
                                ],
                            }
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    convs = ChatGPTParser().parse(src)
    conv_ids = [c.id for c in convs if c.kind == "conversation" and not c.is_group_chat]
    # export_manifest.json shard order respected: 001 before 000!
    assert conv_ids == ["cg-rich-1", "cg-second-in-manifest"]

    rich = next(c for c in convs if c.id == "cg-rich-1")
    all_text = "\n".join(m.content for m in rich.messages)
    assert "HIDDEN NOISE" not in all_text
    assert "search('pg')" not in all_text
    assert "rows=42" in all_text
    assert "PG Docs" in all_text and "MVCC overview" in all_text
    # PUA citations stripped!
    assert "\ue200" not in all_text and "\ue203" not in all_text
    assert "Done! Ready." in all_text
    # Canvas replayed into EmbeddedArtifact!
    assert len(rich.artifacts) == 1
    assert rich.artifacts[0].title == "migrate.py"
    assert rich.artifacts[0].media_type == "code/python"
    assert "postgres16" in rich.artifacts[0].content
    # Gizmo snorlax preserved!
    assert rich.metadata["gizmo_id"] == "g-p-proj123"
    assert rich.metadata["gizmo_type"] == "snorlax"
    assert "chatgpt-project" in rich.metadata["tags"]
    # Pointer resolved via conversation_asset_file_names.json!
    assert rich.attachments[0].filename == "architecture_v2.png"
    assert rich.metadata["parse_warnings"] == []

    # Fallback custom_instructions harvested from user_editable_context!
    ci = next(c for c in convs if c.kind == "custom_instructions")
    assert "Backend infra lead" in ci.messages[0].content
    assert "Be concise" in ci.messages[0].content

    # ChatGPT native_memory harvested from model_editable_context!
    mem = next(c for c in convs if c.kind == "native_memory")
    assert "Postgres 16 on Linux" in mem.messages[0].content

    # Group chat attachments + workspace metadata preserved!
    grp = next(c for c in convs if c.is_group_chat)
    assert grp.metadata["workspace_id"] == "ws-42"
    assert grp.metadata["workspace_name"] == "Core Platform"
    assert grp.metadata["participant_count"] == 3
    assert grp.attachments[0].filename == "architecture_v2.png"
    assert "\ue200" not in grp.messages[0].content

    # _guess_leaf picks latest create_time leaf (not first in dict insertion order!)
    leaf = _guess_leaf(
        {
            "old_leaf": {
                "id": "old_leaf",
                "parent": "root",
                "message": {"create_time": 100.0},
            },
            "new_leaf": {
                "id": "new_leaf",
                "parent": "root",
                "message": {"create_time": 500.0},
            },
        }
    )
    assert leaf == "new_leaf"


def test_claude_extended_layout_blocks_code_cloud_and_chatgpt_model_slugs(tmp_path):
    from liberate.drift import collect_drift

    # 1. Dec 2026 Claude export layout + new content[] block types + claude_code_cloud
    src = tmp_path / "claude_dec2026"
    (src / "light_metadata").mkdir(parents=True)
    (src / "reflections" / "11111111-2222-4333-8444-555555555555").mkdir(parents=True)
    (src / "artifacts").mkdir(parents=True)
    (src / "claude_code_cloud" / "channels").mkdir(parents=True)

    (src / "light_metadata" / "users.json").write_text(json.dumps([{"uuid": "u-1"}]))
    (src / "light_metadata" / "login_history.json").write_text(json.dumps([]))
    (src / "reflections" / "11111111-2222-4333-8444-555555555555" / "time_spent.json").write_text(
        json.dumps({"seconds": 420})
    )
    (src / "artifacts" / "artifacts.json").write_text(
        json.dumps(
            {
                "artifacts": [
                    {
                        "id": "a-1",
                        "title": "Dashboard",
                        "type": "text/html",
                        "kind": "artifact",
                        "link": "https://claude.ai/artifacts/a-1",
                        "created_at": "2026-12-01T00:00:00Z",
                        "updated_at": "2026-12-01T00:01:00Z",
                        "visibility": "private",
                    }
                ]
            }
        )
    )
    (src / "claude_code_cloud" / "agents.json").write_text(json.dumps({"agents": []}))
    (src / "claude_code_cloud" / "channels" / "channels.json").write_text(json.dumps([]))
    (src / "claude_code_cloud" / "channels" / "messages.json").write_text(json.dumps([]))
    (src / "claude_code_cloud" / "channels" / "memberships.json").write_text(json.dumps([]))
    (src / "claude_code_cloud" / "channel_session_transcripts.json").write_text(
        json.dumps(
            {
                "claude_code_cloud": [
                    {
                        "session_id": "sess-alpha-001",
                        "created_at": "2026-12-10T10:02:00Z",
                        "role": "assistant",
                        "content": [{"type": "text", "text": "Fixed the failing test."}],
                    },
                    {
                        "session_id": "sess-alpha-001",
                        "created_at": "2026-12-10T10:00:00Z",
                        "role": "user",
                        "content": [{"type": "text", "text": "Run pytest and fix failures."}],
                    },
                    {
                        "session_id": "sess-beta-002",
                        "created_at": "2026-12-11T09:00:00Z",
                        "role": "user",
                        "content": "Ship the release notes.",
                    },
                ]
            }
        )
    )
    (src / "conversations.json").write_text(
        json.dumps(
            [
                {
                    "uuid": "dec26-blocks",
                    "name": "New Block Types",
                    "created_at": "2026-12-15T10:00:00Z",
                    "updated_at": "2026-12-15T10:05:00Z",
                    "chat_messages": [
                        {
                            "sender": "human",
                            "text": "",
                            "content": [
                                {"type": "injected_prompt_block", "text": "INTERNAL BOILERPLATE"},
                                {
                                    "type": "document",
                                    "title": "spec.md",
                                    "media_type": "text/markdown",
                                    "text": "# Spec",
                                },
                                {
                                    "type": "image",
                                    "name": "diagram.png",
                                    "source": {"media_type": "image/png"},
                                },
                                {"type": "text", "text": "Summarize the spec and diagram."},
                            ],
                        },
                        {
                            "sender": "assistant",
                            "text": "Summary complete.",
                            "content": [
                                {"type": "text", "text": "Summary complete."},
                                {
                                    "type": "tool_call",
                                    "name": "create_file",
                                    "input": {"path": "out.py", "file_text": "print('ok')"},
                                },
                            ],
                        },
                    ],
                }
            ]
        )
    )

    convs = ClaudeParser().parse(src)
    chat = next(c for c in convs if c.id == "dec26-blocks")
    assert chat.metadata["parse_warnings"] == []
    assert "INTERNAL BOILERPLATE" not in chat.messages[0].content
    assert "Summarize the spec" in chat.messages[0].content
    att_names = {a.filename for a in chat.attachments}
    assert {"spec.md", "diagram.png"}.issubset(att_names)
    assert any(a.title == "out.py" for a in chat.artifacts)

    # claude_code_cloud sessions parsed & grouped chronologically with tag
    cc_alpha = next(c for c in convs if c.id == "claude-code-cloud::sess-alpha-001")
    assert "claude-code-cloud" in cc_alpha.metadata["tags"]
    assert cc_alpha.messages[0].role == "user"
    assert cc_alpha.messages[1].role == "assistant"
    assert any(c.id == "claude-code-cloud::sess-beta-002" for c in convs)

    drift_claude = collect_drift(convs, export_path=src, source="claude")
    assert drift_claude.has_drift is False

    # 2. Newer 2026 ChatGPT model slugs produce ZERO baseline drift
    cg_src = tmp_path / "cg_2026_models"
    cg_src.mkdir()
    slugs = ["auto", "gpt-4-1-mini", "gpt-5-6", "gpt-5-mini", "gpt-6", "gpt-6-mini", "o3-mini"]
    (cg_src / "conversations-000.json").write_text(
        json.dumps(
            [
                {
                    "id": f"cg-m-{i}",
                    "title": f"Chat {slug}",
                    "create_time": 1765000000.0 + i,
                    "update_time": 1765000100.0 + i,
                    "default_model_slug": slug,
                    "current_node": "a1",
                    "mapping": {
                        "a1": {
                            "id": "a1",
                            "parent": None,
                            "children": [],
                            "message": {
                                "author": {"role": "assistant"},
                                "create_time": 1765000010.0 + i,
                                "weight": 1.0,
                                "recipient": "all",
                                "metadata": {"model_slug": slug},
                                "content": {"content_type": "text", "parts": ["ok"]},
                            },
                        }
                    },
                }
                for i, slug in enumerate(slugs)
            ]
        )
    )
    cg_convs = ChatGPTParser().parse(cg_src)
    drift_cg = collect_drift(cg_convs, export_path=cg_src, source="chatgpt")
    assert drift_cg.has_drift is False


def test_chatgpt_dnr_shared_context_latest_only_canvas_bounds_and_all_pointers(tmp_path):
    src = tmp_path / "cg_review"
    src.mkdir()
    (src / "shared_conversations.json").write_text(json.dumps([{"conversation_id": "cg-shared"}]))
    (src / "conversations-000.json").write_text(
        json.dumps(
            [
                # DNR conversation — its context MUST NOT be harvested!
                {
                    "id": "cg-dnr",
                    "title": "DNR Secret",
                    "is_do_not_remember": True,
                    "create_time": 9000.0,
                    "update_time": 9000.0,
                    "current_node": "u1",
                    "mapping": {
                        "sys": {
                            "id": "sys",
                            "parent": None,
                            "children": ["u1"],
                            "message": {
                                "author": {"role": "system"},
                                "create_time": 9000.0,
                                "content": {
                                    "content_type": "model_editable_context",
                                    "model_set_context": "DNR_SECRET_MEMORY_DO_NOT_HARVEST",
                                },
                            },
                        },
                        "u1": {
                            "id": "u1",
                            "parent": "sys",
                            "children": [],
                            "message": {
                                "author": {"role": "user"},
                                "content": {"content_type": "text", "parts": ["hi"]},
                            },
                        },
                    },
                },
                # Shared conversation — its context MUST NOT be harvested!
                {
                    "id": "cg-shared",
                    "title": "Shared Chat",
                    "create_time": 8000.0,
                    "update_time": 8000.0,
                    "current_node": "u1",
                    "mapping": {
                        "sys": {
                            "id": "sys",
                            "parent": None,
                            "children": ["u1"],
                            "message": {
                                "author": {"role": "system"},
                                "create_time": 8000.0,
                                "content": {
                                    "content_type": "user_editable_context",
                                    "user_profile": "SHARED_SECRET_PROFILE_DO_NOT_HARVEST",
                                },
                            },
                        },
                        "u1": {
                            "id": "u1",
                            "parent": "sys",
                            "children": [],
                            "message": {
                                "author": {"role": "user"},
                                "content": {"content_type": "text", "parts": ["hi"]},
                            },
                        },
                    },
                },
                # Newer normal conversation (ts=5000) listed BEFORE older one (ts=2000)
                {
                    "id": "cg-newer",
                    "title": "Newer Chat",
                    "create_time": 5000.0,
                    "update_time": 5000.0,
                    "current_node": "u1",
                    "mapping": {
                        "sys": {
                            "id": "sys",
                            "parent": None,
                            "children": ["u1"],
                            "message": {
                                "author": {"role": "system"},
                                "create_time": 5000.0,
                                "content": {
                                    "content_type": "model_editable_context",
                                    "model_set_context": "CURRENT_LATEST_MEMORY_SNAPSHOT",
                                },
                            },
                        },
                        "u1": {
                            "id": "u1",
                            "parent": "sys",
                            "children": [],
                            "message": {
                                "author": {"role": "user"},
                                "content": {"content_type": "text", "parts": ["hi"]},
                            },
                        },
                    },
                },
                # Older normal conversation (ts=2000) — must NOT overwrite or concat with newer!
                {
                    "id": "cg-older",
                    "title": "Older Chat With Canvas And Multimodal",
                    "create_time": 2000.0,
                    "update_time": 2000.0,
                    "current_node": "a_multi",
                    "mapping": {
                        "sys": {
                            "id": "sys",
                            "parent": None,
                            "children": ["c1"],
                            "message": {
                                "author": {"role": "system"},
                                "create_time": 2000.0,
                                "content": {
                                    "content_type": "model_editable_context",
                                    "model_set_context": "OBSOLETE_DELETED_MEMORY_SNAPSHOT",
                                },
                            },
                        },
                        "c1": {
                            "id": "c1",
                            "parent": "sys",
                            "children": ["c_bad_target"],
                            "message": {
                                "author": {"role": "assistant"},
                                "recipient": "canmore.create_textdoc",
                                "content": {
                                    "content_type": "code",
                                    "text": json.dumps(
                                        {
                                            "name": "app.py",
                                            "type": "code/python",
                                            "content": "aaaaX",
                                        }
                                    ),
                                },
                            },
                        },
                        # Explicit missing target must warn and NOT overwrite app.py!
                        "c_bad_target": {
                            "id": "c_bad_target",
                            "parent": "c1",
                            "children": ["c_redos"],
                            "message": {
                                "author": {"role": "assistant"},
                                "recipient": "canmore.update_textdoc",
                                "content": {
                                    "content_type": "code",
                                    "text": json.dumps(
                                        {"name": "other.py", "content": "CORRUPTED"}
                                    ),
                                },
                            },
                        },
                        # Catastrophic backtracking regex must be rejected safely!
                        "c_redos": {
                            "id": "c_redos",
                            "parent": "c_bad_target",
                            "children": ["a_multi"],
                            "message": {
                                "author": {"role": "assistant"},
                                "recipient": "canmore.update_textdoc",
                                "content": {
                                    "content_type": "code",
                                    "text": json.dumps(
                                        {
                                            "updates": [
                                                {
                                                    "pattern": "(a+)+$",
                                                    "replacement": "boom",
                                                    "multiple": True,
                                                }
                                            ]
                                        }
                                    ),
                                },
                            },
                        },
                        # Combined multimodal object: audio + video + 2 frames -> ALL 4 pointers
                        "a_multi": {
                            "id": "a_multi",
                            "parent": "c_redos",
                            "children": [],
                            "message": {
                                "author": {"role": "user"},
                                "content": {
                                    "content_type": "multimodal_text",
                                    "parts": [
                                        "Check this clip.",
                                        {
                                            "content_type": (
                                                "real_time_user_audio_video_asset_pointer"
                                            ),
                                            "audio_asset_pointer": {
                                                "asset_pointer": "sediment://audio-1"
                                            },
                                            "video_container_asset_pointer": {
                                                "asset_pointer": "sediment://video-1"
                                            },
                                            "frames_asset_pointers": [
                                                {"asset_pointer": "sediment://frame-1"},
                                                {"asset_pointer": "sediment://frame-2"},
                                                {"asset_pointer": "sediment://audio-1"},
                                            ],
                                        },
                                    ],
                                },
                            },
                        },
                    },
                },
            ]
        )
    )

    convs = ChatGPTParser().parse(src)
    # 1. DNR & shared contexts NOT harvested; ONLY single latest snapshot emitted!
    assert not any(c.kind == "custom_instructions" for c in convs)
    mems = [c for c in convs if c.kind == "native_memory"]
    assert len(mems) == 1
    assert mems[0].messages[0].content == "CURRENT_LATEST_MEMORY_SNAPSHOT"
    assert "DNR_SECRET" not in mems[0].messages[0].content
    assert "OBSOLETE_DELETED" not in mems[0].messages[0].content

    # 2. Canvas explicit target safety & ReDoS guard + all 4 deduplicated multimodal pointers
    older = next(c for c in convs if c.id == "cg-older")
    assert older.artifacts[0].content == "aaaaX"
    assert "canvas_update_unresolved_target" in older.metadata["parse_warnings"]
    assert "canvas_update_skipped_unsafe_pattern" in older.metadata["parse_warnings"]
    ptrs = [a.original_path for a in older.attachments]
    assert ptrs == [
        "sediment://audio-1",
        "sediment://video-1",
        "sediment://frame-1",
        "sediment://frame-2",
    ]


def test_claude_cloud_aggregation_utc_sort_uuidless_branch_image_manifest_and_drift_hash(tmp_path):
    from liberate.cli import main
    from liberate.drift import collect_drift, format_drift_notice, write_drift_report

    src = tmp_path / "claude_review"
    (src / "part-001" / "claude_code_cloud").mkdir(parents=True)
    (src / "part-002" / "claude_code_cloud").mkdir(parents=True)

    # Same session split across TWO files with mixed timezone offsets (+02:00 vs Z)
    (src / "part-001" / "claude_code_cloud" / "channel_session_transcripts.json").write_text(
        json.dumps(
            {
                "claude_code_cloud": [
                    {
                        "session_id": "shared-sess-1",
                        "created_at": "2026-12-10T11:30:00+02:00",  # 09:30 UTC (FIRST!)
                        "role": "user",
                        "content": [{"type": "text", "text": "First chronological turn."}],
                    }
                ]
            }
        )
    )
    (src / "part-002" / "claude_code_cloud" / "channel_session_transcripts.json").write_text(
        json.dumps(
            {
                "claude_code_cloud": [
                    {
                        "session_id": "shared-sess-1",
                        "created_at": "2026-12-10T10:00:00Z",  # 10:00 UTC (SECOND!)
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": "Second chronological turn."},
                            {"type": "alice.smith"},  # PII-shaped unknown block token!
                        ],
                    }
                ]
            }
        )
    )
    # Linear conversation with one uuid-less message + image block without original_path
    (src / "conversations.json").write_text(
        json.dumps(
            [
                {
                    "uuid": "uuidless-conv",
                    "name": "UUIDless Linear Chat",
                    "created_at": "2026-12-10T10:00:00Z",
                    "updated_at": "2026-12-10T10:05:00Z",
                    "chat_messages": [
                        {
                            "uuid": "m1",
                            "parent_message_uuid": None,
                            "sender": "human",
                            "text": "First message with image.",
                            "content": [
                                {"type": "text", "text": "First message with image."},
                                {"type": "image", "name": "whiteboard.png"},
                            ],
                            "created_at": "2026-12-10T10:00:00Z",
                        },
                        {
                            "uuid": "m2",
                            "parent_message_uuid": "m1",
                            "sender": "assistant",
                            "text": "Second message.",
                            "created_at": "2026-12-10T10:01:00Z",
                        },
                        {
                            # Missing uuid & parent_message_uuid with latest timestamp!
                            "sender": "human",
                            "text": "Third message without uuid must NOT drop conversation.",
                            "created_at": "2026-12-10T10:05:00Z",
                        },
                    ],
                }
            ]
        )
    )

    convs = ClaudeParser().parse(src)
    # 1. Cross-file session aggregated into ONE conversation sorted by UTC!
    cc = [c for c in convs if c.id == "claude-code-cloud::shared-sess-1"]
    assert len(cc) == 1
    assert cc[0].messages[0].content == "First chronological turn."
    assert cc[0].messages[1].content == "Second chronological turn."

    # 2. UUID-less message does NOT drop linear conversation!
    uc = next(c for c in convs if c.id == "uuidless-conv")
    assert len(uc.messages) == 3

    # 3. Unknown block token "alice.smith" NEVER appears in drift_report.json or stderr notice!
    drift = collect_drift(convs, export_path=src, source="claude")
    rpath = write_drift_report(drift, tmp_path / "meta")
    raw_report = rpath.read_text(encoding="utf-8")
    notice = format_drift_notice(drift)
    assert "alice.smith" not in raw_report
    assert "alice.smith" not in notice
    assert any(t.startswith("hash:") for t in drift.unknown_block_types)

    # 4. Claude image block survives into automatic media_manifest.json!
    out_dir = tmp_path / "vault_out"
    rc = main(
        [
            "export",
            str(src),
            "-o",
            str(out_dir),
            "--min-signal",
            "-1",
            "--min-messages",
            "1",
        ]
    )
    assert rc == 0
    mm = json.loads((out_dir / "meta" / "media_manifest.json").read_text(encoding="utf-8"))
    assert any(m["filename"] == "whiteboard.png" for m in mm["media_files"])


def test_canvas_strict_regex_rejects_quantified_groups_and_prechecks_expansion():
    from liberate.parsers.chatgpt import _bounded_canvas_replace, _is_safe_canvas_regex

    # Unsafe patterns rejected structurally
    for bad in (
        "(a+)+$",
        "(ab)+",
        "(a|b)+",
        "(foo|bar)",
        "a+b+c+",
        "(?=foo)bar",
        r"(foo)\1",
        "a" * 600,
    ):
        assert _is_safe_canvas_regex(bad) is False, f"Expected unsafe: {bad!r}"

    # Simple literal & single bounded non-nested atom quantifier accepted
    for good in ("old_value", r"version_\d{1,4}", r"line_[0-9]{1,3}", "colou?r"):
        assert _is_safe_canvas_regex(good) is True, f"Expected safe: {good!r}"

    # Pre-allocation expansion check aborts BEFORE allocating 10 MiB (> 2 MiB cap)
    doc = "a" * 10_000
    rep = "X" * 1_000
    res, warn = _bounded_canvas_replace(doc, "a", rep, multiple=True)
    assert res is None
    assert warn == "canvas_update_skipped_size_limit"

    # Normal bounded replacement succeeds cleanly
    res2, warn2 = _bounded_canvas_replace("hello old world", "old", "new", multiple=False)
    assert res2 == "hello new world"
    assert warn2 is None


def test_canvas_replay_malformed_truncated_oversized_and_nomatch_handling(tmp_path):
    from liberate.drift import collect_drift
    from liberate.parsers.chatgpt import _MAX_CANVAS_UPDATES, _replay_canvas

    # 1. Valid create + valid no-match pattern remains a 100% clean no-op
    artifacts_ok: list = []
    state_ok: dict = {}
    warns_ok: list[str] = []
    last = _replay_canvas(
        "canmore.create_textdoc",
        {"text": json.dumps({"name": "clean_doc", "type": "code/python", "content": "x = 1\n"})},
        0,
        artifacts_ok,
        state_ok,
        None,
        warns_ok,
    )
    assert last == "clean_doc"
    last = _replay_canvas(
        "canmore.update_textdoc",
        {
            "text": json.dumps(
                {
                    "name": "clean_doc",
                    "updates": [{"pattern": "does_not_exist", "replacement": "y = 2"}],
                }
            )
        },
        1,
        artifacts_ok,
        state_ok,
        last,
        warns_ok,
    )
    assert len(artifacts_ok) == 1
    assert artifacts_ok[0].content == "x = 1\n"
    assert artifacts_ok[0].incomplete is False
    assert artifacts_ok[0].skipped_updates == 0
    assert warns_ok == []

    # 2. Truncated JSON naming doc_a marks ONLY doc_a incomplete (doc_b stays untouched),
    #    truncated JSON naming ghost_doc emits unresolved_target without marking either doc,
    #    and truncated JSON without name falls back to last_canvas_key (doc_b).
    artifacts: list = []
    state: dict = {}
    warns: list[str] = []
    last = _replay_canvas(
        "canmore.create_textdoc",
        {"text": json.dumps({"name": "doc_a", "content": "version_a_1"})},
        0,
        artifacts,
        state,
        None,
        warns,
    )
    last = _replay_canvas(
        "canmore.create_textdoc",
        {"text": json.dumps({"name": "doc_b", "content": "version_b_1"})},
        1,
        artifacts,
        state,
        last,
        warns,
    )
    assert last == "doc_b"

    # Truncated JSON naming doc_a explicitly
    _replay_canvas(
        "canmore.update_textdoc",
        {"text": '{"name": "doc_a", "updates": ['},
        2,
        artifacts,
        state,
        last,
        warns,
    )
    assert state["doc_a"].content == "version_a_1"
    assert state["doc_a"].incomplete is True
    assert state["doc_a"].skipped_updates == 1
    assert state["doc_b"].incomplete is False
    assert warns[-1] == "canvas_update_malformed_payload"

    # Truncated JSON naming non-existent ghost_doc -> unresolved target, doc_b still clean!
    _replay_canvas(
        "canmore.update_textdoc",
        {"text": '{"name": "ghost_doc", "updates": ['},
        3,
        artifacts,
        state,
        last,
        warns,
    )
    assert state["doc_b"].incomplete is False
    assert state["doc_a"].skipped_updates == 1
    assert warns[-1] == "canvas_update_unresolved_target"

    # Truncated JSON with no name hint -> falls back to last_canvas_key (doc_b)
    _replay_canvas(
        "canmore.update_textdoc",
        {"text": '{"updates": ['},
        4,
        artifacts,
        state,
        last,
        warns,
    )
    assert state["doc_b"].content == "version_b_1"
    assert state["doc_b"].incomplete is True
    assert state["doc_b"].skipped_updates == 1
    assert warns[-1] == "canvas_update_malformed_payload"

    # Non-dict content, empty raw_text, non-dict payload, missing content/updates, non-list updates
    for bad_content in (
        "not-a-dict",
        {"text": ""},
        {"text": "[]"},
        {"text": json.dumps({"name": "doc_a"})},
        {"text": json.dumps({"name": "doc_a", "updates": "not-a-list"})},
    ):
        prev_len = len(warns)
        _replay_canvas("canmore.update_textdoc", bad_content, 5, artifacts, state, last, warns)
        assert len(warns) == prev_len + 1
        assert warns[-1] == "canvas_update_malformed_payload"

    # 3. Malformed update entries & oversized updates batch
    art_batch: list = []
    state_batch: dict = {}
    warns_batch: list[str] = []
    lb = _replay_canvas(
        "canmore.create_textdoc",
        {"text": json.dumps({"name": "batch_doc", "content": "alpha beta"})},
        0,
        art_batch,
        state_batch,
        None,
        warns_batch,
    )
    _replay_canvas(
        "canmore.update_textdoc",
        {
            "text": json.dumps(
                {
                    "name": "batch_doc",
                    "updates": [
                        "not-a-dict",
                        {"pattern": 123, "replacement": "x"},
                        {"pattern": "alpha", "replacement": "ALPHA"},
                    ],
                }
            )
        },
        1,
        art_batch,
        state_batch,
        lb,
        warns_batch,
    )
    assert state_batch["batch_doc"].content == "ALPHA beta"
    assert state_batch["batch_doc"].incomplete is True
    assert state_batch["batch_doc"].skipped_updates == 2
    assert warns_batch.count("canvas_update_invalid_entry") == 2

    oversized_updates = [
        {"pattern": "never_hits", "replacement": "z"} for _ in range(_MAX_CANVAS_UPDATES + 5)
    ]
    _replay_canvas(
        "canmore.update_textdoc",
        {"text": json.dumps({"name": "batch_doc", "updates": oversized_updates})},
        2,
        art_batch,
        state_batch,
        lb,
        warns_batch,
    )
    assert "canvas_update_truncated_batch" in warns_batch
    assert state_batch["batch_doc"].skipped_updates == 7

    # 4. Malformed create_textdoc & update before any create emit explicit warnings
    warns_create: list[str] = []
    for bad_create in (
        "not-a-dict",
        {"text": ""},
        {"text": '{"name": "broken", "content": '},
        {"text": "[]"},
        {"text": json.dumps({"name": "empty_doc", "content": ""})},
    ):
        _replay_canvas("canmore.create_textdoc", bad_create, 0, [], {}, None, warns_create)
    assert warns_create == ["canvas_create_malformed_payload"] * 5

    warns_early: list[str] = []
    _replay_canvas(
        "canmore.update_textdoc",
        {"text": json.dumps({"updates": [{"pattern": "a", "replacement": "b"}]})},
        0,
        [],
        {},
        None,
        warns_early,
    )
    assert warns_early == ["canvas_update_unresolved_target"]

    # 5. End-to-end parser + zero-PII collect_drift classification for all new warning codes
    src = tmp_path / "canvas_drift"
    src.mkdir()
    conv = _cg_conv(
        "c-canvas-drift",
        "Canvas Drift",
        [
            _cg_msg("u1", "root", "user", "Create and update canvas."),
            _cg_msg(
                "c_bad",
                "u1",
                "assistant",
                "",
                ct="code",
                extra_content={"text": '{"name": "secret_title_leak", "content": '},
                recipient="canmore.create_textdoc",
            ),
            _cg_msg(
                "c_ok",
                "c_bad",
                "assistant",
                "",
                ct="code",
                extra_content={"text": json.dumps({"name": "good_doc", "content": "hello world"})},
                recipient="canmore.create_textdoc",
            ),
            _cg_msg(
                "u_bad",
                "c_ok",
                "assistant",
                "",
                ct="code",
                extra_content={"text": '{"name": "good_doc", "updates": ['},
                recipient="canmore.update_textdoc",
            ),
            _cg_msg(
                "u_inv",
                "u_bad",
                "assistant",
                "",
                ct="code",
                extra_content={
                    "text": json.dumps(
                        {"name": "good_doc", "updates": [{"pattern": None, "replacement": "x"}]}
                    )
                },
                recipient="canmore.update_textdoc",
            ),
            _cg_msg(
                "u_ov",
                "u_inv",
                "assistant",
                "",
                ct="code",
                extra_content={
                    "text": json.dumps({"name": "good_doc", "updates": oversized_updates})
                },
                recipient="canmore.update_textdoc",
            ),
            _cg_msg("a_end", "u_ov", "assistant", "Done."),
        ],
    )
    (src / "conversations.json").write_text(json.dumps([conv]), encoding="utf-8")
    parsed = detect_and_parse(src)
    drift = collect_drift(parsed, source="chatgpt")
    assert drift.canvas_updates_skipped == 4
    assert drift.warning_counts["canvas_create_malformed_payload"] == 1
    assert drift.warning_counts["canvas_update_malformed_payload"] == 1
    assert drift.warning_counts["canvas_update_invalid_entry"] == 1
    assert drift.warning_counts["canvas_update_truncated_batch"] == 1
    assert "secret_title_leak" not in json.dumps(drift.to_dict())
