"""Generate committed synthetic export fixtures (DEV tool).

Emits fully synthetic ChatGPT + Claude exports under tests/fixtures/synthetic/ that
exercise at least one of every kind of thing in the format baseline. 100% fake content
(no private data). Re-run after the baseline grows, then commit the regenerated tree.

    python tools/build_synthetic.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ROOT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "synthetic"
FAKE_UUID = "00000000-0000-4000-8000-{:012d}"

# coverage targets pulled from the baseline (kept in sync via the coverage test)
MESSAGE_CONTENT_TYPES = ["text", "multimodal_text", "thoughts", "reasoning_recap"]
# asset-pointer content types live INSIDE multimodal_text parts (faithful to real data)
ASSET_CONTENT_TYPES = [
    "image_asset_pointer",
    "audio_asset_pointer",
    "audio_transcription",
    "real_time_user_audio_video_asset_pointer",
]
MODEL_SLUGS = [
    "gpt-4",
    "gpt-4-browsing",
    "gpt-4-dalle",
    "gpt-4-gizmo",
    "gpt-4-mobile",
    "gpt-4o",
    "gpt-4o-mini",
    "gpt-5",
    "gpt-5-1",
    "gpt-5-1-thinking",
    "gpt-5-2",
    "gpt-5-2-thinking",
    "gpt-5-3",
    "gpt-5-4-thinking",
    "gpt-5-5",
    "gpt-5-5-thinking",
    "gpt-5-t-mini",
    "gpt-5-thinking",
    "o1-preview",
    "research",
    "text-davinci-002-render-paid",
    "text-davinci-002-render-sha",
]
MIME_TYPES = [
    "application/msword",
    "application/octet-stream",
    "application/pdf",
    "application/vnd.ms-excel",
    "application/vnd.ms-outlook",
    "application/zip",
    "audio/x-m4a",
    "image/heic",
    "image/jpeg",
    "image/png",
    "image/svg+xml",
    "image/webp",
    "text/csv",
    "text/html",
    "text/html; charset=UTF-8",
    "text/html; charset=utf-8",
    "text/html;charset=UTF-8",
    "text/html;charset=utf-8",
    "text/markdown",
    "text/plain",
    "video/quicktime",
]
CLAUDE_BLOCK_TYPES = ["text", "thinking", "token_budget", "flag", "tool_use", "tool_result"]


def _w(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def _node(nid, parent, children, role=None, ctype="text", model=None):
    msg = None
    if role is not None:
        content = {"content_type": ctype}
        if ctype == "text":
            content["parts"] = ["Synthetic message text covering the text content type."]
        elif ctype == "multimodal_text":
            content["parts"] = ["Synthetic multimodal text."] + [
                {
                    "content_type": a,
                    "asset_pointer": "file-service://fake",
                    "size_bytes": 1,
                    "width": 1,
                    "height": 1,
                    "fovea": 1,
                    "metadata": {},
                }
                for a in ASSET_CONTENT_TYPES
            ]
        elif ctype == "thoughts":
            content["thoughts"] = [
                {
                    "summary": "fake",
                    "content": "Synthetic reasoning.",
                    "chunks": [],
                    "finished": True,
                }
            ]
            content["source_analysis_msg_id"] = nid
        elif ctype == "reasoning_recap":
            content["content"] = "Synthetic reasoning recap."
        msg = {
            "id": nid,
            "author": {"role": role, "name": None, "metadata": {}},
            "create_time": 1700000000.0,
            "content": content,
            "status": "finished_successfully",
            "weight": 1.0,
            "metadata": ({"model_slug": model} if model else {}),
            "recipient": "all",
        }
    return {"id": nid, "message": msg, "parent": parent, "children": children}


def build_chatgpt() -> None:
    d = ROOT / "chatgpt"
    convs = []
    # one conversation per content_type and model, exercising the tree + reasoning
    for i, ct in enumerate(MESSAGE_CONTENT_TYPES):
        model = MODEL_SLUGS[i % len(MODEL_SLUGS)]
        root, u, a = f"r{i}", f"u{i}", f"a{i}"
        convs.append(
            {
                "id": FAKE_UUID.format(i),
                "conversation_id": FAKE_UUID.format(i),
                "title": f"Synthetic {ct}",
                "create_time": 1700000000.0,
                "update_time": 1700000100.0,
                "current_node": a,
                "default_model_slug": model,
                "is_archived": False,
                "is_starred": False,
                "is_do_not_remember": (i == 0),
                "memory_scope": "global",
                "is_study_mode": False,
                "conversation_template_id": None,
                "voice": None,
                "plugin_ids": None,
                "moderation_results": [],
                "mapping": {
                    root: _node(root, None, [u]),
                    u: _node(u, root, [a], "user", ct),
                    a: _node(a, u, [], "assistant", "text", model),
                },
            }
        )
    # cover remaining model_slugs that did not get used above
    for j, model in enumerate(MODEL_SLUGS):
        idx = 1000 + j
        root, u, a = f"mr{j}", f"mu{j}", f"ma{j}"
        convs.append(
            {
                "id": FAKE_UUID.format(idx),
                "title": f"Synthetic model {model}",
                "create_time": 1700000000.0,
                "update_time": 1700000100.0,
                "current_node": a,
                "default_model_slug": model,
                "is_do_not_remember": False,
                "mapping": {
                    root: _node(root, None, [u]),
                    u: _node(u, root, [a], "user", "text"),
                    a: _node(a, u, [], "assistant", "text", model),
                },
            }
        )
    # conversation exercising attachment casing drift (mime_type vs mimeType, is_big_paste)
    convs.append(
        {
            "id": FAKE_UUID.format(2000),
            "title": "Synthetic attachments",
            "create_time": 1700000000.0,
            "update_time": 1700000100.0,
            "current_node": "aa",
            "default_model_slug": "gpt-4o",
            "is_do_not_remember": False,
            "mapping": {
                "ar": _node("ar", None, ["au"]),
                "au": _node("au", "ar", ["aa"], "user", "text"),
                "aa": {
                    "id": "aa",
                    "parent": "au",
                    "children": [],
                    "message": {
                        "id": "aa",
                        "author": {"role": "assistant", "name": None},
                        "create_time": 1700000000.0,
                        "content": {"content_type": "text", "parts": ["ok"]},
                        "metadata": {
                            "model_slug": "gpt-4o",
                            "attachments": [
                                {
                                    "id": "att1",
                                    "name": "doc.pdf",
                                    "size": 1,
                                    "mime_type": "application/pdf",
                                    "file_token_size": 1,
                                },
                                {
                                    "id": "att2",
                                    "name": "scan.pdf",
                                    "size": 1,
                                    "mimeType": "application/pdf",
                                    "fileTokenSize": 1,
                                },
                                {"id": "att3", "name": "pasted", "is_big_paste": True},
                            ],
                        },
                    },
                },
            },
        }
    )
    _w(d / "conversations-000.json", convs)
    _w(
        d / "user.json",
        {
            "birth_year": 1990,
            "chatgpt_plus_user": True,
            "email": "synthetic@example.test",
            "id": "user-FAKE",
            "phone_number": "+10000000000",
        },
    )
    _w(
        d / "user_settings.json",
        [
            {
                "user_id": "user-FAKE",
                "habitat_object_version": 1,
                "announcements": {"oai/apps/hasSeenFake": True},
                "beta_settings": {"fake": True},
                "settings": {
                    "custom_instructions": {
                        "about_user_message": "Synthetic custom instruction.",
                        "about_model_message": "Be concise.",
                    }
                },
            }
        ],
    )
    _w(
        d / "message_feedback.json",
        [
            {
                "conversation_id": FAKE_UUID.format(0),
                "id": "a0",
                "rating": "thumbs_up",
                "content": "{}",
                "create_time": 1.0,
                "update_time": 1.0,
                "user_id": "u",
                "workspace_id": None,
            },
            {
                "conversation_id": FAKE_UUID.format(1),
                "id": "a1",
                "rating": "thumbs_down",
                "content": "{}",
                "create_time": 1.0,
                "update_time": 1.0,
                "user_id": "u",
                "workspace_id": None,
            },
        ],
    )
    _w(
        d / "shared_conversations.json",
        [
            {
                "conversation_id": FAKE_UUID.format(0),
                "id": "share-1",
                "is_anonymous": True,
                "title": "Synthetic shared",
            }
        ],
    )
    _w(
        d / "group_chats.json",
        {
            "chats": [
                {
                    "id": "gc-1",
                    "name": "Synthetic group",
                    "assistant_name": "ChatGPT",
                    "members": [{"id": "user-FAKE"}],
                    "should_auto_respond": False,
                    "workspace_id": None,
                    "created_at": "2026-01-01T00:00:00Z",
                    "updated_at": "2026-01-01T00:00:00Z",
                    "last_action_at": None,
                    "last_read_at": None,
                    "messages": [
                        {
                            "id": "gm1",
                            "role": "user",
                            "text": "hi",
                            "attachments": [],
                            "created_at": "2026-01-01T00:00:00Z",
                            "updated_at": "2026-01-01T00:00:00Z",
                        }
                    ],
                }
            ]
        },
    )
    _w(
        d / "library_files.json",
        [
            {
                "file_id": "file-FAKE",
                "file_name": "synthetic.bin",
                "mime_type": m,
                "file_size_bytes": 1,
                "is_project": False,
                "initiating_conversation_id": None,
                "deleted_at": None,
                "created_at": "2026-01-01T00:00:00Z",
            }
            for m in MIME_TYPES
        ],
    )
    _w(
        d / "conversation_asset_file_names.json",
        {"file-FAKEASSET00000000000000.dat": "synthetic.png"},
    )
    _w(
        d / "export_manifest.json",
        {
            "version": 1,
            "manifest_file": "export_manifest.json",
            "export_files": [{"path": "conversations-000.json", "size_bytes": 1}],
            "logical_files": {"conversations.json": ["conversations-000.json"]},
        },
    )
    (d / "chat.html").write_text("<html><!-- synthetic --></html>", encoding="utf-8")
    (d / "file-FAKEASSET00000000000000.dat").write_bytes(b"\x00")
    (d / "file_FAKEASSET00000000000000.dat").write_bytes(b"\x00")


def _claude_block(btype):
    base = {
        "start_timestamp": "2026-01-01T00:00:00Z",
        "stop_timestamp": "2026-01-01T00:00:01Z",
        "flags": [],
        "type": btype,
    }
    if btype == "text":
        base.update({"text": "Synthetic assistant text.", "citations": []})
    elif btype == "thinking":
        base.update(
            {
                "thinking": "Synthetic chain of thought.",
                "summaries": [],
                "cut_off": False,
                "truncated": False,
                "signature": "x",
                "alternative_display_type": None,
            }
        )
    elif btype == "token_budget":
        base.update({"remaining": 1000})
    elif btype == "flag":
        base.update({"flag": "synthetic", "helpline": None})
    return base


def build_claude() -> None:
    d = ROOT / "claude"
    # assistant message exercising every block type + all three artifact mechanisms + buckets
    art_blocks = [
        {
            "type": "tool_use",
            "name": "create_file",
            "input": {"path": "app.py", "file_text": "print('synthetic')", "description": "x"},
        },
        {
            "type": "tool_use",
            "name": "str_replace",
            "input": {"path": "app.py", "old_str": "synthetic", "new_str": "synthetic-v2"},
        },
        {
            "type": "tool_use",
            "name": "visualize:show_widget",
            "input": {
                "title": "Synthetic widget",
                "loading_messages": [],
                "widget_code": "X" * 600,
            },
        },
        {
            "type": "tool_use",
            "name": "web_search",
            "input": {"query": "synthetic"},
        },  # other_tool_use
        {
            "type": "tool_use",
            "name": "some_unknown_tool",  # unrecognized payload
            "input": {"content": "Y" * 600},
        },
        {
            "type": "tool_result",
            "name": "web_search",
            "tool_use_id": "t1",
            "is_error": False,
            "content": [],
            "structured_content": {},
            "meta": {},
            "display_content": None,
        },
    ]
    other_types = [
        _claude_block(b) for b in CLAUDE_BLOCK_TYPES if b not in ("tool_use", "tool_result", "text")
    ]
    convs = [
        {
            "uuid": FAKE_UUID.format(1),
            "name": "Synthetic Claude",
            "summary": "synthetic summary",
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
                    "updated_at": "2026-01-01T10:00:00Z",
                    "attachments": [
                        {
                            "file_name": "note.txt",
                            "file_size": 1,
                            "file_type": "txt",
                            "extracted_content": "synthetic extracted text",
                        }
                    ],
                    "files": [{"file_uuid": "f1", "file_name": "img.png"}],
                    "content": [
                        {
                            "type": "text",
                            "text": "build a file",
                            "citations": [],
                            "start_timestamp": "2026-01-01T10:00:00Z",
                            "stop_timestamp": "2026-01-01T10:00:00Z",
                            "flags": [],
                        }
                    ],
                },
                {
                    "uuid": "m2",
                    "sender": "assistant",
                    "text": "done",
                    "parent_message_uuid": "m1",
                    "created_at": "2026-01-01T10:01:00Z",
                    "updated_at": "2026-01-01T10:01:00Z",
                    "attachments": [],
                    "files": [],
                    "content": [_claude_block("text")] + art_blocks + other_types,
                },
            ],
        },
        # branched conversation (two children of b1)
        {
            "uuid": FAKE_UUID.format(2),
            "name": "Synthetic branched",
            "summary": "",
            "created_at": "2026-01-02T10:00:00Z",
            "updated_at": "2026-01-02T10:05:00Z",
            "account": {},
            "chat_messages": [
                {
                    "uuid": "b1",
                    "sender": "human",
                    "text": "hi",
                    "parent_message_uuid": None,
                    "created_at": "2026-01-02T10:00:00Z",
                    "attachments": [],
                    "files": [],
                    "content": [
                        {
                            "type": "text",
                            "text": "hi",
                            "citations": [],
                            "flags": [],
                            "start_timestamp": "x",
                            "stop_timestamp": "x",
                        }
                    ],
                },
                {
                    "uuid": "b2a",
                    "sender": "assistant",
                    "text": "old branch",
                    "parent_message_uuid": "b1",
                    "created_at": "2026-01-02T10:01:00Z",
                    "attachments": [],
                    "files": [],
                    "content": [
                        {
                            "type": "text",
                            "text": "old branch",
                            "citations": [],
                            "flags": [],
                            "start_timestamp": "x",
                            "stop_timestamp": "x",
                        }
                    ],
                },
                {
                    "uuid": "b2b",
                    "sender": "assistant",
                    "text": "new branch",
                    "parent_message_uuid": "b1",
                    "created_at": "2026-01-02T10:02:00Z",
                    "attachments": [],
                    "files": [],
                    "content": [
                        {
                            "type": "text",
                            "text": "new branch",
                            "citations": [],
                            "flags": [],
                            "start_timestamp": "x",
                            "stop_timestamp": "x",
                        }
                    ],
                },
            ],
        },
    ]
    _w(d / "conversations.json", convs)
    _w(
        d / "memories.json",
        [
            {
                "conversations_memory": "Synthetic consolidated memory blob.",
                "account_uuid": FAKE_UUID.format(99),
            }
        ],
    )
    _w(
        d / "users.json",
        {
            "uuid": FAKE_UUID.format(98),
            "full_name": "Synthetic User",
            "email_address": "synthetic@example.test",
            "verified_phone_number": "+10000000000",
        },
    )
    _w(
        d / "projects" / f"{FAKE_UUID.format(3)}.json",
        {
            "uuid": FAKE_UUID.format(3),
            "name": "Synthetic Project",
            "is_private": True,
            "is_starter_project": False,
            "prompt_template": "Be concise.",
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-01T00:00:00Z",
            "creator": {"uuid": FAKE_UUID.format(97), "full_name": "Synthetic User"},
            "description": "synthetic",
            "docs": [
                {
                    "uuid": FAKE_UUID.format(4),
                    "filename": "notes.md",
                    "content": "Synthetic project knowledge.",
                    "created_at": "2026-01-01T00:00:00Z",
                }
            ],
        },
    )
    # starter project (must be filtered by the parser)
    _w(
        d / "projects" / f"{FAKE_UUID.format(5)}.json",
        {
            "uuid": FAKE_UUID.format(5),
            "name": "How to use Claude",
            "is_starter_project": True,
            "prompt_template": "ignore",
            "docs": [],
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-01T00:00:00Z",
            "creator": {},
            "description": "",
            "is_private": False,
        },
    )
    _w(
        d / "design_chats" / f"{FAKE_UUID.format(6)}.json",
        {
            "uuid": FAKE_UUID.format(6),
            "title": "Synthetic design chat",
            "project": FAKE_UUID.format(3),
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-01T00:00:00Z",
            "messages": [
                {
                    "uuid": "dm1",
                    "role": "user",
                    "parent_message_uuid": None,
                    "content": {
                        "id": "dm1",
                        "role": "user",
                        "content": "design please",
                        "authorName": "User",
                        "authorAccountUuid": "fake",
                        "timestamp": "2026-01-01T00:00:00Z",
                        "turnInputTokens": 1,
                        "contentBlocks": [{"type": "text", "text": "design please"}],
                    },
                },
                {
                    "uuid": "dm2",
                    "role": "assistant",
                    "parent_message_uuid": "dm1",
                    "content": {
                        "id": "dm2",
                        "role": "assistant",
                        "content": "here is a design",
                        "authorName": "Claude",
                        "timestamp": "2026-01-01T00:01:00Z",
                        "contentBlocks": [{"type": "text", "text": "here is a design"}],
                    },
                },
            ],
        },
    )


def main() -> int:
    import shutil

    if ROOT.exists():
        shutil.rmtree(ROOT)
    build_chatgpt()
    build_claude()
    print(f"Wrote synthetic fixtures to {ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
