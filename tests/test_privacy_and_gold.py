"""Tests for source privacy exclusions, Gold-only bundles, and cross-source isolation."""

from __future__ import annotations

import json
import zipfile

import pytest

from liberate.archive import Archive, catalog_archive_media
from liberate.cli import main
from liberate.extractors.extract import extract_conversation
from liberate.extractors.llm import LLMProvider
from liberate.ingest.bridge import push_bundle_zip
from liberate.output.bundle import build_bundle
from liberate.parsers.base import NormalizedConversation, NormalizedMessage
from liberate.vault_io import read_vault


def test_verified_source_exclusions_honored_before_vault_skill_and_bundle(tmp_path):
    src = tmp_path / "chatgpt_export"
    src.mkdir()
    convs = [
        {
            "id": "conv-normal",
            "title": "Public Architecture",
            "create_time": 1700000000,
            "update_time": 1700000100,
            "current_node": "n2",
            "mapping": {
                "n1": {
                    "id": "n1",
                    "parent": None,
                    "children": ["n2"],
                    "message": {
                        "id": "m1",
                        "author": {"role": "user"},
                        "create_time": 1700000001,
                        "content": {"content_type": "text", "parts": ["Let us use PostgreSQL 16."]},
                    },
                },
                "n2": {
                    "id": "n2",
                    "parent": "n1",
                    "children": [],
                    "message": {
                        "id": "m2",
                        "author": {"role": "assistant"},
                        "create_time": 1700000005,
                        "content": {"content_type": "text", "parts": ["PostgreSQL 16 noted."]},
                    },
                },
            },
        },
        {
            "id": "conv-private",
            "title": "Private Medical Note",
            "is_do_not_remember": True,
            "create_time": 1700000200,
            "update_time": 1700000300,
            "current_node": "p2",
            "mapping": {
                "p1": {
                    "id": "p1",
                    "parent": None,
                    "children": ["p2"],
                    "message": {
                        "id": "pm1",
                        "author": {"role": "user"},
                        "create_time": 1700000201,
                        "content": {"content_type": "text", "parts": ["SECRET_DNR_CANARY_999"]},
                    },
                },
                "p2": {
                    "id": "p2",
                    "parent": "p1",
                    "children": [],
                    "message": {
                        "id": "pm2",
                        "author": {"role": "assistant"},
                        "create_time": 1700000205,
                        "content": {"content_type": "text", "parts": ["Understood."]},
                    },
                },
            },
        },
    ]
    (src / "conversations.json").write_text(json.dumps(convs), encoding="utf-8")
    (src / "group_chats.json").write_text(
        json.dumps(
            {
                "chats": [
                    {
                        "id": "grp-dnr",
                        "name": "Private Group",
                        "do_not_remember": True,
                        "messages": [{"role": "user", "text": "GROUP_DNR_CANARY_888"}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (src / "library_files.json").write_text(
        json.dumps(
            {
                "files": [
                    {"id": "f-dnr", "name": "private.pdf", "do_not_remember": True},
                    {"id": "f-ok", "name": "public.pdf"},
                ]
            }
        ),
        encoding="utf-8",
    )

    with Archive(src) as ar:
        media = catalog_archive_media(ar)
    assert [m["filename"] for m in media] == ["public.pdf"]

    out_dir = tmp_path / "out"
    assert main(["export", str(src), "-o", str(out_dir), "--skill"]) == 0
    all_text = "\n".join(
        p.read_text(encoding="utf-8", errors="ignore") for p in out_dir.rglob("*") if p.is_file()
    )
    assert "SECRET_DNR_CANARY_999" not in all_text
    assert "GROUP_DNR_CANARY_888" not in all_text
    assert "Public Architecture" in all_text


def test_extract_refuses_dnr_conversation_by_default():
    class _ExplodingProvider(LLMProvider):
        name = "boom"
        default_model = "boom-1"

        def extract(self, system_prompt: str, content: str) -> str:
            raise AssertionError("LLM must never be called for DNR conversations")

    dnr_conv = NormalizedConversation(
        id="dnr-1",
        source="claude",
        title="Private",
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T00:00:00Z",
        messages=[NormalizedMessage(role="user", content="Do not extract this.")],
        do_not_remember=True,
    )
    res = extract_conversation(dnr_conv, _ExplodingProvider())
    assert res.items == []
    assert "do_not_remember" in (res.skip_reason or "")


def test_cross_source_dnr_does_not_leak_and_dnr_bundle_blocked_on_push(tmp_path):
    vault = tmp_path / "vault"
    (vault / "conversations" / "claude").mkdir(parents=True)
    (vault / "extracted" / "facts").mkdir(parents=True)

    (vault / "conversations" / "claude" / "private.md").write_text(
        "---\nid: shared-id\ntype: conversation\nnote_type: conversation\ntitle: Private\n"
        "source: claude\ndo_not_remember: true\ntags: [imported, claude]\n---\n\nPrivate body.\n",
        encoding="utf-8",
    )
    (vault / "extracted" / "facts" / "claude-fact.md").write_text(
        "---\nid: f-claude\ntype: fact\nnote_type: fact\ntitle: Claude Derived\n"
        "source: claude\nsource_conversation_id: shared-id\ntags: [imported]\n---\n\n"
        "Secret fact.\n",
        encoding="utf-8",
    )
    (vault / "extracted" / "facts" / "chatgpt-fact.md").write_text(
        "---\nid: f-cg\ntype: fact\nnote_type: fact\ntitle: ChatGPT Unrelated\n"
        "source: chatgpt\nsource_conversation_id: shared-id\ntags: [imported]\n---\n\n"
        "Clean fact.\n",
        encoding="utf-8",
    )

    zip_default = tmp_path / "gold.zip"
    stats = build_bundle(vault, zip_default)
    assert stats.memories == 1
    with zipfile.ZipFile(zip_default) as zf:
        mems = [json.loads(ln) for ln in zf.read("memories.jsonl").decode().splitlines() if ln]
    assert [m["id"] for m in mems] == ["f-cg"]

    # Handcrafted bundle with do_not_remember=true is ALWAYS refused on push
    zip_dnr = tmp_path / "with_dnr.zip"
    with zipfile.ZipFile(zip_dnr, "w") as zf:
        zf.writestr(
            "manifest.json",
            json.dumps(
                {
                    "schema_version": "1.0.0",
                    "counts": {
                        "memories": 1,
                        "relationships": 0,
                        "contexts": 0,
                        "artifacts": 0,
                        "documents": 0,
                    },
                }
            ),
        )
        zf.writestr(
            "memories.jsonl",
            json.dumps(
                {
                    "id": "dnr-note",
                    "content": "Private body.",
                    "memory_type": "fact",
                    "metadata": {"note_type": "fact", "do_not_remember": True},
                }
            )
            + "\n",
        )
        for sec in ("relationships", "contexts", "artifacts", "documents"):
            zf.writestr(f"{sec}.jsonl", "")
    with pytest.raises(ValueError, match="do_not_remember"):
        push_bundle_zip(zip_dnr, dry_run=True)


def test_claude_cloud_dnr_and_non_list_guards(tmp_path):
    src = tmp_path / "claude_src"
    src.mkdir()
    (src / "conversations.json").write_text(
        json.dumps(
            [
                {
                    "uuid": "c-ok",
                    "name": "Safe Chat",
                    "summary": {"unexpected": "dict"},
                    "chat_messages": [
                        {
                            "sender": "human",
                            "text": "Hello",
                            "attachments": "not-a-list",
                            "files": 123,
                            "files_v2": {"bad": True},
                        },
                        {"sender": "assistant", "text": "World"},
                    ],
                },
                {
                    "uuid": "c-dnr",
                    "name": "Flagged Claude Chat",
                    "do_not_remember": True,
                    "chat_messages": [
                        {"sender": "human", "text": "CLAUDE_DNR_CANARY"},
                        {"sender": "assistant", "text": "Ack"},
                    ],
                },
            ]
        ),
        encoding="utf-8",
    )
    out = tmp_path / "out"
    assert main(["export", str(src), "-o", str(out)]) == 0
    notes = read_vault(out / "vault")
    titles = [n.title for n in notes]
    assert "Safe Chat" in titles
    assert "Flagged Claude Chat" not in titles


def test_dnr_enforced_across_claude_design_memories_projects_and_chatgpt_context(tmp_path):
    # Claude: flagged design chat, flagged memories.json entry, flagged project, missing cloud sid
    c_src = tmp_path / "claude_priv"
    (c_src / "design_chats").mkdir(parents=True)
    (c_src / "projects").mkdir(parents=True)
    (c_src / "claude_code_cloud").mkdir(parents=True)
    (c_src / "conversations.json").write_text(
        json.dumps(
            [
                {
                    "uuid": "c-ok",
                    "name": "Normal Claude Chat",
                    "chat_messages": [
                        {"sender": "human", "text": "We decided to adopt SQLite."},
                        {"sender": "assistant", "text": "Noted."},
                    ],
                },
                {
                    "uuid": "dup-conflict",
                    "name": "Conflict DNR Copy",
                    "do_not_remember": True,
                    "chat_messages": [
                        {"sender": "human", "text": "CONFLICT_CANARY_SECRET"},
                        {"sender": "assistant", "text": "Ack"},
                    ],
                },
                {
                    "uuid": "dup-conflict",
                    "name": "Conflict Unflagged Copy",
                    "chat_messages": [
                        {"sender": "human", "text": "CONFLICT_CANARY_SECRET"},
                        {"sender": "assistant", "text": "Ack"},
                    ],
                },
                {
                    "uuid": "ambig-flag",
                    "name": "Ambiguous Flag Chat",
                    "do_not_remember": [],
                    "chat_messages": [
                        {"sender": "human", "text": "AMBIG_FLAG_CANARY"},
                        {"sender": "assistant", "text": "Ack"},
                    ],
                },
            ]
        ),
        encoding="utf-8",
    )
    (c_src / "design_chats" / "dc1.json").write_text(
        json.dumps(
            {
                "id": "dc-dnr",
                "title": "Flagged Design",
                "do_not_remember": True,
                "messages": [
                    {"role": "user", "content": {"content": "DESIGN_DNR_CANARY"}},
                    {"role": "assistant", "content": {"content": "Ack"}},
                ],
            }
        ),
        encoding="utf-8",
    )
    (c_src / "memories.json").write_text(
        json.dumps([{"do_not_remember": True, "conversations_memory": "MEM_DNR_CANARY"}]),
        encoding="utf-8",
    )
    (c_src / "projects" / "p1.json").write_text(
        json.dumps(
            {
                "uuid": "p-dnr",
                "name": "Secret Project",
                "do_not_remember": True,
                "prompt_template": "PROJ_DNR_CANARY",
            }
        ),
        encoding="utf-8",
    )
    (c_src / "claude_code_cloud" / "channel_session_transcripts.json").write_text(
        json.dumps(
            [
                {"role": "user", "content": "UNKEYED_CLOUD_A"},
                {"role": "assistant", "content": "UNKEYED_CLOUD_B"},
            ]
        ),
        encoding="utf-8",
    )

    c_out = tmp_path / "c_out"
    assert main(["export", str(c_src), "-o", str(c_out), "--skill", "--bundle"]) == 0
    all_c_text = "\n".join(
        p.read_text(encoding="utf-8", errors="ignore") for p in c_out.rglob("*") if p.is_file()
    )
    for canary in (
        "DESIGN_DNR_CANARY",
        "MEM_DNR_CANARY",
        "PROJ_DNR_CANARY",
        "CONFLICT_CANARY_SECRET",
        "AMBIG_FLAG_CANARY",
        "UNKEYED_CLOUD_A",
    ):
        assert canary not in all_c_text, f"Leaked {canary}"

    # ChatGPT: DNR on user_editable_context block + DNR library_files binary match
    g_src = tmp_path / "cg_priv"
    g_src.mkdir()
    (g_src / "conversations-000.json").write_text(
        json.dumps(
            [
                {
                    "id": "cg-1",
                    "title": "Normal Chat",
                    "current_node": "m2",
                    "mapping": {
                        "r": {"id": "r", "parent": None, "children": ["ctx"]},
                        "ctx": {
                            "id": "ctx",
                            "parent": "r",
                            "children": ["m1"],
                            "message": {
                                "author": {"role": "system"},
                                "content": {
                                    "content_type": "user_editable_context",
                                    "is_do_not_remember": True,
                                    "user_instructions": "CG_CTX_DNR_CANARY",
                                },
                            },
                        },
                        "m1": {
                            "id": "m1",
                            "parent": "ctx",
                            "children": ["m2"],
                            "message": {
                                "author": {"role": "user"},
                                "content": {"content_type": "text", "parts": ["Hello"]},
                            },
                        },
                        "m2": {
                            "id": "m2",
                            "parent": "m1",
                            "children": [],
                            "message": {
                                "author": {"role": "assistant"},
                                "content": {"content_type": "text", "parts": ["World"]},
                            },
                        },
                    },
                }
            ]
        ),
        encoding="utf-8",
    )
    (g_src / "library_files.json").write_text(
        json.dumps(
            {"files": [{"id": "file-123", "name": "EXCLUDED.pdf", "do_not_remember": True}]}
        ),
        encoding="utf-8",
    )
    (g_src / "conversation_asset_file_names.json").write_text(
        json.dumps({"file-123": "EXCLUDED.pdf"}),
        encoding="utf-8",
    )
    (g_src / "file-123.pdf").write_bytes(b"%PDF-1.4\n")

    g_out = tmp_path / "g_out"
    assert main(["export", str(g_src), "-o", str(g_out)]) == 0
    all_g_text = "\n".join(
        p.read_text(encoding="utf-8", errors="ignore") for p in g_out.rglob("*") if p.is_file()
    )
    assert "CG_CTX_DNR_CANARY" not in all_g_text
    assert "EXCLUDED.pdf" not in all_g_text


def test_dnr_project_memory_and_conversation_attachment_excluded_from_bundle_and_media_manifest(
    tmp_path,
):
    # Claude: DNR project's memories.json project_memories entry must also be excluded
    c_src = tmp_path / "claude_proj_mem_dnr"
    (c_src / "projects").mkdir(parents=True)
    (c_src / "conversations.json").write_text(
        json.dumps(
            [
                {
                    "uuid": "c-ok",
                    "name": "Regular Chat",
                    "chat_messages": [
                        {"sender": "human", "text": "Normal question"},
                        {"sender": "assistant", "text": "Normal answer"},
                    ],
                },
                {
                    "uuid": "c-conflict",
                    "name": "Conflicting Secret",
                    "do_not_remember": True,
                    "chat_messages": [
                        {"sender": "human", "text": "SECRET_INSPECT_CANARY"},
                        {"sender": "assistant", "text": "Ack"},
                    ],
                },
                {
                    "uuid": "c-conflict",
                    "name": "Conflicting Unflagged",
                    "chat_messages": [
                        {"sender": "human", "text": "SECRET_INSPECT_CANARY"},
                        {"sender": "assistant", "text": "Ack"},
                    ],
                },
            ]
        ),
        encoding="utf-8",
    )
    (c_src / "projects" / "p-secret.json").write_text(
        json.dumps(
            {
                "uuid": "proj-secret-uuid",
                "name": "Excluded Project",
                "do_not_remember": True,
                "prompt_template": "SECRET_PROJ_TEMPLATE",
            }
        ),
        encoding="utf-8",
    )
    (c_src / "memories.json").write_text(
        json.dumps(
            [
                {
                    "conversations_memory": "Keep general memory.",
                    "project_memories": {
                        "proj-secret-uuid": "SECRET_PROJ_MEMORY_CANARY",
                    },
                }
            ]
        ),
        encoding="utf-8",
    )

    from liberate.inspect_cmd import inspect_export

    ins = inspect_export(c_src)
    top_titles = [t["title"] for t in ins["top_threads"]]
    assert "Conflicting Unflagged" not in top_titles
    assert "Conflicting Secret" not in top_titles
    assert ins["excluded_dnr"] >= 4  # 2 conflicting convs + 1 DNR project + 1 DNR project memory

    c_out = tmp_path / "c_out_pm"
    assert main(["export", str(c_src), "-o", str(c_out), "--bundle"]) == 0
    all_text = "\n".join(
        p.read_text(encoding="utf-8", errors="ignore") for p in c_out.rglob("*") if p.is_file()
    )
    assert "SECRET_PROJ_MEMORY_CANARY" not in all_text
    assert "Keep general memory." in all_text
    with zipfile.ZipFile(c_out / "penfield-bundle.zip", "r") as zf:
        mems = zf.read("memories.jsonl").decode("utf-8")
    assert "SECRET_PROJ_MEMORY_CANARY" not in mems
    assert "Keep general memory." in mems

    # ChatGPT: archive binary attached to a DNR conversation (not flagged in library_files)
    # must NOT appear in meta/media_manifest.json!
    g_src = tmp_path / "cg_dnr_att_manifest"
    g_src.mkdir()
    (g_src / "conversations-000.json").write_text(
        json.dumps(
            [
                {
                    "id": "cg-dnr-att",
                    "title": "Private Attachment Chat",
                    "is_do_not_remember": True,
                    "current_node": "m1",
                    "mapping": {
                        "m1": {
                            "id": "m1",
                            "parent": None,
                            "children": [],
                            "message": {
                                "author": {"role": "user"},
                                "content": {"content_type": "text", "parts": ["See attached"]},
                                "metadata": {
                                    "attachments": [
                                        {"id": "file-dnr-999", "name": "DNR_SECRET_DOC.pdf"}
                                    ]
                                },
                            },
                        }
                    },
                },
                {
                    "id": "cg-keep-att",
                    "title": "Public Attachment Chat",
                    "current_node": "m2",
                    "mapping": {
                        "m2": {
                            "id": "m2",
                            "parent": None,
                            "children": [],
                            "message": {
                                "author": {"role": "user"},
                                "content": {"content_type": "text", "parts": ["Public doc"]},
                                "metadata": {
                                    "attachments": [{"id": "file-ok-1", "name": "PUBLIC_DOC.pdf"}]
                                },
                            },
                        }
                    },
                },
            ]
        ),
        encoding="utf-8",
    )
    (g_src / "library_files.json").write_text(
        json.dumps(
            {
                "files": [
                    {"id": "file-dnr-999", "name": "DNR_SECRET_DOC.pdf"},
                    {"id": "file-ok-1", "name": "PUBLIC_DOC.pdf"},
                ]
            }
        ),
        encoding="utf-8",
    )
    (g_src / "conversation_asset_file_names.json").write_text(
        json.dumps({"file-dnr-999": "DNR_SECRET_DOC.pdf", "file-ok-1": "PUBLIC_DOC.pdf"}),
        encoding="utf-8",
    )
    (g_src / "file-dnr-999.pdf").write_bytes(b"%PDF-1.4\n")
    (g_src / "file-ok-1.pdf").write_bytes(b"%PDF-1.4\n")

    g_out = tmp_path / "g_out_manifest"
    assert main(["export", str(g_src), "-o", str(g_out)]) == 0
    manifest_text = (g_out / "meta" / "media_manifest.json").read_text(encoding="utf-8")
    assert "DNR_SECRET_DOC.pdf" not in manifest_text
    assert "file-dnr-999" not in manifest_text
    assert "PUBLIC_DOC.pdf" in manifest_text


def test_include_dnr_cli_flag_removed(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "conversations.json").write_text("[]", encoding="utf-8")
    for argv in (
        ["export", str(src), "--include-dnr"],
        ["extract", str(src), "--include-dnr"],
        ["inspect", str(src), "--include-dnr"],
    ):
        with pytest.raises(SystemExit) as exc_info:
            main(argv)
        assert exc_info.value.code == 2


def test_empty_dnr_records_duplicate_project_memories_and_initiating_conv_media_excluded(
    tmp_path, capsys
):
    # 1. Claude: empty-body DNR project -> project_memories excluded;
    #    duplicate project_memories order-independent fail-closed;
    #    empty DNR conversation collides with unflagged populated copy -> excluded with warning!
    c_src = tmp_path / "claude_edge_dnr"
    (c_src / "projects").mkdir(parents=True)
    (c_src / "conversations.json").write_text(
        json.dumps(
            [
                {
                    "uuid": "c-empty-collision",
                    "name": "Empty DNR",
                    "do_not_remember": True,
                    "chat_messages": [],
                },
                {
                    "uuid": "c-empty-collision",
                    "name": "Populated Copy",
                    "chat_messages": [
                        {"sender": "human", "text": "CLAUDE_EMPTY_COLLISION_CANARY"},
                        {"sender": "assistant", "text": "Ack"},
                    ],
                },
                {
                    "uuid": "c-clean",
                    "name": "Clean Chat",
                    "chat_messages": [
                        {"sender": "human", "text": "Public question"},
                        {"sender": "assistant", "text": "Public answer"},
                    ],
                },
            ]
        ),
        encoding="utf-8",
    )
    (c_src / "projects" / "empty-dnr-proj.json").write_text(
        json.dumps({"uuid": "empty-proj-uuid", "name": "Empty Secret", "do_not_remember": True}),
        encoding="utf-8",
    )
    (c_src / "memories.json").write_text(
        json.dumps(
            [
                {
                    "conversations_memory": "Keep general memory.",
                    "project_memories": {
                        "empty-proj-uuid": "EMPTY_PROJ_MEM_CANARY",
                        "dup-pm-uuid": "DUP_PM_CLEAN_FIRST_CANARY",
                    },
                },
                {
                    "do_not_remember": True,
                    "project_memories": {
                        "dup-pm-uuid": "DUP_PM_EXCLUDED_SECOND_CANARY",
                    },
                },
            ]
        ),
        encoding="utf-8",
    )

    c_out = tmp_path / "claude_edge_out"
    assert main(["export", str(c_src), "-o", str(c_out), "--bundle"]) == 0
    err = capsys.readouterr().err
    assert "Warning: skipped" in err and "ambiguous" in err
    all_c = "\n".join(
        p.read_text(encoding="utf-8", errors="ignore") for p in c_out.rglob("*") if p.is_file()
    )
    assert "CLAUDE_EMPTY_COLLISION_CANARY" not in all_c
    assert "EMPTY_PROJ_MEM_CANARY" not in all_c
    assert "DUP_PM_CLEAN_FIRST_CANARY" not in all_c
    assert "DUP_PM_EXCLUDED_SECOND_CANARY" not in all_c
    assert "Keep general memory." in all_c

    # 2. ChatGPT: empty DNR conversation collides with unflagged copy;
    #    order-independent library_files exclusion + initiating_conversation_id filtering
    #    exclude flagged files from BOTH archive_media AND media_files!
    g_src = tmp_path / "cg_edge_dnr"
    g_src.mkdir()
    (g_src / "conversations-000.json").write_text(
        json.dumps(
            [
                {
                    "id": "cg-empty-col",
                    "title": "Empty DNR",
                    "is_do_not_remember": True,
                    "current_node": None,
                    "mapping": {},
                },
                {
                    "id": "cg-empty-col",
                    "title": "Populated Unflagged",
                    "current_node": "m1",
                    "mapping": {
                        "m1": {
                            "id": "m1",
                            "parent": None,
                            "children": [],
                            "message": {
                                "author": {"role": "user"},
                                "content": {
                                    "content_type": "text",
                                    "parts": ["CG_EMPTY_COLLISION_CANARY"],
                                },
                            },
                        }
                    },
                },
                {
                    "id": "cg-dnr-init",
                    "title": "DNR Initiating Conv",
                    "is_do_not_remember": True,
                    "current_node": "m2",
                    "mapping": {
                        "m2": {
                            "id": "m2",
                            "parent": None,
                            "children": [],
                            "message": {
                                "author": {"role": "user"},
                                "content": {"content_type": "text", "parts": ["Private"]},
                            },
                        }
                    },
                },
                {
                    "id": "cg-public",
                    "title": "Public Chat",
                    "current_node": "m3",
                    "mapping": {
                        "m3": {
                            "id": "m3",
                            "parent": None,
                            "children": [],
                            "message": {
                                "author": {"role": "user"},
                                "content": {"content_type": "text", "parts": ["Referencing files"]},
                                "metadata": {
                                    "attachments": [
                                        {"id": "file-dup-order", "name": "LATER_DNR.pdf"},
                                        {"id": "file-init-dnr", "name": "INIT_DNR.pdf"},
                                        {"id": "file-public", "name": "PUBLIC_OK.pdf"},
                                    ]
                                },
                            },
                        }
                    },
                },
            ]
        ),
        encoding="utf-8",
    )
    (g_src / "library_files.json").write_text(
        json.dumps(
            {
                "files": [
                    {"id": "file-dup-order", "name": "LATER_DNR.pdf"},
                    {"id": "file-dup-order", "name": "LATER_DNR.pdf", "do_not_remember": True},
                    {
                        "id": "file-init-dnr",
                        "name": "INIT_DNR.pdf",
                        "initiating_conversation_id": "cg-dnr-init",
                    },
                    {"id": "file-public", "name": "PUBLIC_OK.pdf"},
                ]
            }
        ),
        encoding="utf-8",
    )
    (g_src / "file-dup-order.pdf").write_bytes(b"%PDF-1.4\n")
    (g_src / "file-init-dnr.pdf").write_bytes(b"%PDF-1.4\n")
    (g_src / "file-public.pdf").write_bytes(b"%PDF-1.4\n")

    g_out = tmp_path / "cg_edge_out"
    assert main(["export", str(g_src), "-o", str(g_out)]) == 0
    all_g = "\n".join(
        p.read_text(encoding="utf-8", errors="ignore") for p in g_out.rglob("*") if p.is_file()
    )
    assert "CG_EMPTY_COLLISION_CANARY" not in all_g
    manifest_text = (g_out / "meta" / "media_manifest.json").read_text(encoding="utf-8")
    assert "LATER_DNR.pdf" not in manifest_text
    assert "file-dup-order" not in manifest_text
    assert "INIT_DNR.pdf" not in manifest_text
    assert "file-init-dnr" not in manifest_text
    assert "PUBLIC_OK.pdf" in manifest_text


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


def test_shared_conversations_fails_closed_on_corrupt_file(tmp_path):
    src = tmp_path / "bad_shared"
    src.mkdir()
    conv = _cg_conv("c1", "Maybe Shared", [_cg_msg("u1", "root", "user", "hi")])
    (src / "conversations-000.json").write_text(json.dumps([conv]), encoding="utf-8")
    (src / "shared_conversations.json").write_text("{corrupt json", encoding="utf-8")

    out_fail = tmp_path / "out_fail"
    with pytest.raises(SystemExit) as exc:
        main(["export", str(src), "-o", str(out_fail)])
    assert "--include-shared" in str(exc.value)
    assert not (out_fail / "vault").exists()

    # With --include-shared explicitly passed, export succeeds cleanly
    out_ok = tmp_path / "out_ok"
    assert main(["export", str(src), "-o", str(out_ok), "--include-shared"]) == 0
    assert len(list((out_ok / "vault" / "conversations" / "chatgpt").glob("*.md"))) == 1


def test_shared_conversations_missing_conversation_id_fails_closed(tmp_path):
    src = tmp_path / "shared_missing_cid"
    src.mkdir()
    (src / "conversations-000.json").write_text(
        json.dumps([_cg_conv_turns("c1", "Chat", [("user", "hi"), ("assistant", "hello")])]),
        encoding="utf-8",
    )
    (src / "shared_conversations.json").write_text(
        json.dumps([{"title": "No conversation_id field here"}]),
        encoding="utf-8",
    )

    with pytest.raises(SystemExit) as exc:
        main(["export", str(src), "-o", str(tmp_path / "out_fail")])
    assert "missing conversation_id" in str(exc.value)

    # Explicitly opting in with --include-shared succeeds
    out_ok = tmp_path / "out_ok"
    assert main(["export", str(src), "-o", str(out_ok), "--include-shared"]) == 0
    assert len(read_vault(out_ok / "vault")) >= 1
