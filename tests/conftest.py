"""Synthetic fixtures (NO private data) mirroring real Claude and ChatGPT export shapes."""

from __future__ import annotations

import json

import pytest


def _node(nid, parent, children, role=None, text=None, ctype="text", model=None, extra=None):
    msg = None
    if role is not None:
        content = {"content_type": ctype}
        if ctype == "text":
            content["parts"] = [text or ""]
        elif ctype == "thoughts":
            content["thoughts"] = [{"content": text or "", "summary": "s"}]
        elif ctype == "reasoning_recap":
            content["content"] = text or ""
        msg = {
            "id": nid,
            "author": {"role": role, "name": None},
            "create_time": 1700000000.0,
            "content": content,
            "metadata": {"model_slug": model} if model else {},
        }
        if extra:
            msg.update(extra)
    return {"id": nid, "parent": parent, "children": children, "message": msg}


@pytest.fixture
def chatgpt_export(tmp_path):
    d = tmp_path / "chatgpt"
    d.mkdir()
    convs = [
        {
            "id": "c1",
            "conversation_id": "c1",
            "title": "React decision",
            "create_time": 1700000000.0,
            "update_time": 1700000100.0,
            "current_node": "n2",
            "default_model_slug": "gpt-4o",
            "is_do_not_remember": False,
            "mapping": {
                "root": _node("root", None, ["n1"]),
                "n1": _node(
                    "n1",
                    "root",
                    ["n2"],
                    "user",
                    "We decided to use React for the dashboard project because the team "
                    "already knows it and the libraries fit.",
                ),
                "n2": _node(
                    "n2", "n1", [], "assistant", "Great choice, here is why.", model="gpt-4o"
                ),
            },
        },
        {  # do-not-remember conversation (should be skipped by default)
            "id": "c2",
            "title": "Secret",
            "create_time": 1700000000.0,
            "update_time": 1700000100.0,
            "current_node": "m2",
            "is_do_not_remember": True,
            "mapping": {
                "r": _node("r", None, ["m1"]),
                "m1": _node("m1", "r", ["m2"], "user", "remember nothing here please and thanks"),
                "m2": _node("m2", "m1", [], "assistant", "ok understood, moving on now"),
            },
        },
        {  # reasoning conv (thoughts has no parts)
            "id": "c3",
            "title": "Reasoning",
            "create_time": 1700000000.0,
            "update_time": 1700000100.0,
            "current_node": "t2",
            "mapping": {
                "tr": _node("tr", None, ["t1"]),
                "t1": _node("t1", "tr", ["tt"], "user", "think hard about primes for me please"),
                "tt": _node("tt", "t1", ["t2"], "assistant", "let me reason", ctype="thoughts"),
                "t2": _node("t2", "tt", [], "assistant", "The answer is 7 and here is the why."),
            },
        },
    ]
    (d / "conversations-000.json").write_text(json.dumps(convs))
    (d / "user_settings.json").write_text(
        json.dumps(
            [
                {
                    "settings": {
                        "custom_instructions": {"about_user_message": "I prefer concise answers."}
                    }
                }
            ]
        )
    )
    (d / "message_feedback.json").write_text(
        json.dumps([{"conversation_id": "c1", "id": "n2", "rating": "thumbs_up"}])
    )
    return d


@pytest.fixture
def claude_export(tmp_path):
    d = tmp_path / "claude"
    d.mkdir()
    convs = [
        {
            "uuid": "cc1",
            "name": "Build a file",
            "summary": "made app.py",
            "created_at": "2026-01-01T10:00:00Z",
            "updated_at": "2026-01-01T10:05:00Z",
            "account": {},
            "chat_messages": [
                {
                    "uuid": "m1",
                    "sender": "human",
                    "text": "build a file",
                    "parent_message_uuid": None,
                    "created_at": "2026-01-01T10:00:00Z",
                    "attachments": [],
                    "files": [],
                    "content": [{"type": "text", "text": "build a file"}],
                },
                {
                    "uuid": "m2",
                    "sender": "assistant",
                    "text": "done",
                    "parent_message_uuid": "m1",
                    "created_at": "2026-01-01T10:01:00Z",
                    "attachments": [],
                    "files": [],
                    "content": [
                        {"type": "thinking", "thinking": "hmm"},
                        {
                            "type": "tool_use",
                            "name": "create_file",
                            "input": {"path": "app.py", "file_text": "print(1)"},
                        },
                        {
                            "type": "tool_use",
                            "name": "str_replace",
                            "input": {
                                "path": "app.py",
                                "old_str": "print(1)",
                                "new_str": "print(2)",
                            },
                        },
                        {"type": "text", "text": "done"},
                    ],
                },
            ],
        },
        {  # branched: m2b is newer than m2a, both children of m1 -> leaf = m2b
            "uuid": "cc2",
            "name": "Branched",
            "summary": "",
            "created_at": "2026-01-02T10:00:00Z",
            "updated_at": "2026-01-02T10:05:00Z",
            "chat_messages": [
                {
                    "uuid": "b1",
                    "sender": "human",
                    "text": "hi",
                    "parent_message_uuid": None,
                    "created_at": "2026-01-02T10:00:00Z",
                    "content": [{"type": "text", "text": "hi"}],
                },
                {
                    "uuid": "b2a",
                    "sender": "assistant",
                    "text": "old branch",
                    "parent_message_uuid": "b1",
                    "created_at": "2026-01-02T10:01:00Z",
                    "content": [{"type": "text", "text": "old branch"}],
                },
                {
                    "uuid": "b2b",
                    "sender": "assistant",
                    "text": "new branch",
                    "parent_message_uuid": "b1",
                    "created_at": "2026-01-02T10:02:00Z",
                    "content": [{"type": "text", "text": "new branch"}],
                },
            ],
        },
    ]
    (d / "conversations.json").write_text(json.dumps(convs))
    (d / "memories.json").write_text(
        json.dumps(
            [
                {
                    "conversations_memory": "User prefers brevity and dislikes filler.",
                    "account_uuid": "u1",
                }
            ]
        )
    )
    pdir = d / "projects"
    pdir.mkdir()
    (pdir / "p1.json").write_text(
        json.dumps(
            {
                "uuid": "p1",
                "name": "Proj",
                "is_starter_project": False,
                "prompt_template": "Be concise.",
                "created_at": "2026-01-01T00:00:00Z",
                "docs": [
                    {"uuid": "d1", "filename": "notes.md", "content": "Some project knowledge."}
                ],
            }
        )
    )
    (pdir / "starter.json").write_text(
        json.dumps(
            {
                "uuid": "s1",
                "name": "How to use Claude",
                "is_starter_project": True,
                "prompt_template": "ignore me",
                "docs": [],
            }
        )
    )
    return d
