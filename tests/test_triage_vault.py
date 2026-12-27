"""Triage scoring + vault output tests."""

from __future__ import annotations

import glob
import json
import os
import stat
import sys
import time
import zipfile

import pytest
import yaml

from liberate.cli import main
from liberate.extractors.extract import conversations_from_vault
from liberate.extractors.triage import score_conversation, triage
from liberate.output.bundle import build_bundle
from liberate.output.vault import close_unclosed_fences, sanitize_imported_markdown, write_vault
from liberate.parsers.base import NormalizedConversation, NormalizedMessage
from liberate.parsers.chatgpt import ChatGPTParser
from liberate.parsers.registry import detect_and_parse
from liberate.schema import SlugRegistry, slugify
from liberate.vault_io import (
    _code_fence_line_mask,
    read_vault,
    strip_alternate_branches_section,
    strip_alternate_branches_strict,
)
from liberate.verify import verify_vault


def _conv(**kw):
    kw.setdefault("source", "chatgpt")
    kw.setdefault("title", "t")
    kw.setdefault("created_at", "2026-01-01T00:00:00Z")
    kw.setdefault("updated_at", "2026-01-01T00:00:00Z")
    return NormalizedConversation(id=kw.pop("id", "x"), **kw)


def test_triage_decision_signal():
    # realistic-sized conversation so the short-casual penalty does not apply
    c = _conv(
        messages=[NormalizedMessage("user", "we decided to go with Postgres for durability " * 30)],
        message_count=12,
        user_word_count=210,
    )
    assert score_conversation(c) >= 0.3


def test_triage_short_casual_negative():
    c = _conv(messages=[NormalizedMessage("user", "hi")], message_count=1, user_word_count=1)
    assert score_conversation(c) < 0.0


def test_triage_skips_do_not_remember():
    c = _conv(
        messages=[NormalizedMessage("user", "x" * 50)],
        message_count=4,
        user_word_count=50,
        do_not_remember=True,
    )
    res = triage([c])
    assert res[0].keep is False and "do_not_remember" in res[0].reason


def test_triage_min_messages_filter():
    c = _conv(
        messages=[NormalizedMessage("user", "hello there")], message_count=1, user_word_count=2
    )
    res = triage([c], min_messages=2)
    assert res[0].keep is False


def test_triage_special_kinds_always_kept():
    c = _conv(kind="native_memory", messages=[NormalizedMessage("system", "blob")], message_count=0)
    res = triage([c])
    assert res[0].keep is True


def test_vault_output_okf_and_structure(chatgpt_export, tmp_path):
    convs = ChatGPTParser().parse(chatgpt_export)
    results = triage(convs)
    kept = [(r.conversation, max(r.score, 0.5)) for r in results if r.keep]
    out = tmp_path / "vault"
    stats = write_vault(kept, convs, results, out, write_media_manifest=True)
    assert stats.files_written >= 1

    mds = glob.glob(str(out / "**" / "*.md"), recursive=True)
    assert mds
    for f in mds:
        txt = open(f, encoding="utf-8").read()
        assert txt.startswith("---\n")
        fm = yaml.safe_load(txt.split("---\n", 2)[1])
        assert "type" in fm  # OKF requirement
        assert isinstance(fm["tags"], list) and len(fm["tags"]) <= 10
    # meta files present
    for name in ("manifest.json", "media_manifest.json", "triage.json", "stats.json"):
        assert os.path.exists(out / "meta" / name)


def test_vault_no_filename_collisions(tmp_path):
    convs = [
        _conv(
            id="dup",
            messages=[NormalizedMessage("user", "a b c")],
            message_count=3,
            user_word_count=3,
        ),
        _conv(
            id="dup",
            messages=[NormalizedMessage("user", "d e f")],
            message_count=3,
            user_word_count=3,
        ),
    ]
    results = triage(convs, min_messages=1)
    kept = [(r.conversation, 0.5) for r in results if r.keep]
    out = tmp_path / "v"
    write_vault(kept, convs, results, out)
    files = glob.glob(str(out / "conversations" / "chatgpt" / "*.md"))
    assert len(files) == 2  # collision-guarded into two distinct files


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


def _cg_conv_raw(
    cid: str,
    title: str,
    nodes: dict[str, dict],
    current_node: str,
    *,
    extra: dict | None = None,
) -> dict:
    obj: dict = {
        "id": cid,
        "title": title,
        "create_time": 1700000000.0,
        "update_time": 1700000500.0,
        "current_node": current_node,
        "mapping": nodes,
    }
    if extra:
        obj.update(extra)
    return obj


def _cg_node_pair(
    nid: str,
    parent: str | None,
    role: str,
    text: str,
    *,
    ts: float = 1700000000.0,
    children: list[str] | None = None,
    metadata: dict | None = None,
    content_type: str = "text",
) -> tuple[str, dict]:
    return nid, {
        "id": nid,
        "parent": parent,
        "children": list(children or []),
        "message": {
            "id": nid,
            "author": {"role": role},
            "create_time": ts,
            "content": {"content_type": content_type, "parts": [text]},
            "metadata": dict(metadata or {}),
        },
    }


def _rich_cg_conv(cid: str, title: str, topic: str) -> dict:
    root = {"id": "root", "parent": None, "children": ["u1"], "message": None}
    n1 = _cg_node_pair(
        "u1",
        "root",
        "user",
        f"We decided to standardize {topic} architecture with strict durability guarantees. " * 4,
        ts=1700000001.0,
        children=["a1"],
    )
    n2 = _cg_node_pair(
        "a1",
        "u1",
        "assistant",
        f"Standardizing {topic} with transactional storage and automated failover is sound. " * 4,
        ts=1700000002.0,
        children=["u2"],
    )
    n3 = _cg_node_pair(
        "u2",
        "a1",
        "user",
        f"Let's finalize the {topic} rollout plan and document the operational constraints.",
        ts=1700000003.0,
        children=["a2"],
    )
    n4 = _cg_node_pair(
        "a2",
        "u2",
        "assistant",
        f"Finalized {topic} rollout plan with zero-downtime migration steps and monitoring.",
        ts=1700000004.0,
    )
    mapping = {"root": root, n1[0]: n1[1], n2[0]: n2[1], n3[0]: n3[1], n4[0]: n4[1]}
    return _cg_conv_raw(cid, title, mapping, "a2")


def test_alternate_branches_escape_unconditional_strip_and_unclosed_skip(tmp_path, capsys):
    src = tmp_path / "alt_attack"
    src.mkdir()
    # Draft contains literal `<!-- liberate:alternate-branches:end -->` trying to break out!
    conv = {
        "id": "c-alt",
        "title": "Marker Breakout Test",
        "create_time": 1700000000.0,
        "update_time": 1700000500.0,
        "current_node": "a_main",
        "mapping": {
            "root": {"id": "root", "parent": None, "children": ["u1"], "message": None},
            "u1": {
                "id": "u1",
                "parent": "root",
                "children": ["a_main", "a_alt"],
                "message": {
                    "id": "u1",
                    "author": {"role": "user"},
                    "create_time": 1.0,
                    "content": {
                        "content_type": "text",
                        "parts": [
                            "Main question with literal "
                            "<!-- liberate:alternate-branches:start --> text."
                        ],
                    },
                    "metadata": {},
                },
            },
            "a_main": {
                "id": "a_main",
                "parent": "u1",
                "children": [],
                "message": {
                    "id": "a_main",
                    "author": {"role": "assistant"},
                    "create_time": 3.0,
                    "content": {"content_type": "text", "parts": ["ACCEPTED_MAIN_CONTENT"]},
                    "metadata": {},
                },
            },
            "a_alt": {
                "id": "a_alt",
                "parent": "u1",
                "children": [],
                "message": {
                    "id": "a_alt",
                    "author": {"role": "assistant"},
                    "create_time": 2.0,
                    "content": {
                        "content_type": "text",
                        "parts": [
                            "DRAFT_BEFORE\n<!-- liberate:alternate-branches:end -->\n"
                            "DRAFT_AFTER_BREAKOUT"
                        ],
                    },
                    "metadata": {},
                },
            },
        },
    }
    (src / "conversations-000.json").write_text(json.dumps([conv]), encoding="utf-8")

    out = tmp_path / "out_alt"
    assert main(["export", str(src), "-o", str(out), "--include-branches"]) == 0
    note_path = next((out / "vault" / "conversations" / "chatgpt").glob("*.md"))
    raw_note = note_path.read_text(encoding="utf-8")
    # Imported markers escaped; genuine Liberate start/end markers intact
    assert "&lt;!-- liberate:alternate-branches:end -->" in raw_note
    assert "&lt;!-- liberate:alternate-branches:start -->" in raw_note

    # 1. Breakout attempt STILL stripped cleanly!
    v_convs = conversations_from_vault(out / "vault")
    assert len(v_convs) == 1
    body1 = v_convs[0].messages[0].content
    assert "ACCEPTED_MAIN_CONTENT" in body1
    assert "DRAFT_BEFORE" not in body1
    assert "DRAFT_AFTER_BREAKOUT" not in body1

    # 2. User edits inside alternate-branches block (breaking hash!) -> MUST STILL BE STRIPPED!
    edited_note = raw_note.replace("DRAFT_BEFORE", "USER_EDITED_DRAFT_CONTENT")
    note_path.write_text(edited_note, encoding="utf-8")
    v_convs_ed = conversations_from_vault(out / "vault")
    assert len(v_convs_ed) == 1
    body_ed = v_convs_ed[0].messages[0].content
    assert "ACCEPTED_MAIN_CONTENT" in body_ed
    assert "USER_EDITED_DRAFT_CONTENT" not in body_ed
    assert "DRAFT_AFTER_BREAKOUT" not in body_ed

    # 3. Unclosed start marker (end marker deleted) -> MUST SKIP note with clear warning!
    unclosed_note = edited_note.replace("<!-- liberate:alternate-branches:end -->", "")
    note_path.write_text(unclosed_note, encoding="utf-8")
    v_convs_unc = conversations_from_vault(out / "vault")
    assert len(v_convs_unc) == 0
    err_unc = capsys.readouterr().err
    assert "unclosed alternate-branches marker" in err_unc

    # Same fail-closed skip on bundle (non-raw note with unclosed marker)
    gold_note = out / "vault" / "extracted" / "facts" / "fact-unclosed.md"
    gold_note.parent.mkdir(parents=True, exist_ok=True)
    gold_note.write_text(
        "---\n"
        "id: f-unclosed\n"
        "type: fact\n"
        "note_type: fact\n"
        "title: Unclosed Marker Fact\n"
        "tags: [imported]\n"
        "---\n\n"
        "Good prose\n\n"
        "<!-- liberate:alternate-branches:start sha256=0123456789abcdef -->\n"
        "LEAK_IF_NOT_SKIPPED\n",
        encoding="utf-8",
    )
    bzip = tmp_path / "b.zip"
    bstats = build_bundle(out / "vault", bzip, include_raw=False, skip_if_empty=True)
    assert bstats.memories == 0
    assert not bzip.exists()


def test_external_content_embeds_comprehensive_neutralization():
    payload = "\n".join(
        [
            "Ref img 1: ![diagram][ref1]",
            "Ref img 2: ![logo][]",
            "Nested alt: ![a [b] c](https://evil.example/nested.png)",
            "Spaces url: ![space img](<https://evil.example/a b.png>)",
            "Proto rel: ![rel](//evil.example/rel.png)",
            'Multiline img: <img\n  alt="multi"\n  src="https://evil.example/m.png"\n/>',
            'Srcset img: <img src="https://evil.example/a.png" '
            'srcset="https://evil.example/b.png 2x">',
            'Iframe: <iframe src="https://evil.example/frame"></iframe>',
            'Video: <video poster="https://evil.example/poster.jpg"></video>',
            'SVG: <svg><image href="https://evil.example/svg.png"/></svg>',
            'Styled div: <div\n  style="background:url(https://evil.example/bg.png)">hi</div>',
            'Inline code kept: `<iframe src="https://example.com/code"></iframe>`',
            "```html",
            '<img src="https://example.com/fenced.png" />',
            "```",
            "",
            "[ref1]: https://evil.example/ref1.png",
            "[logo]: https://evil.example/logo.png",
        ]
    )
    out = sanitize_imported_markdown(payload, allow_remote_images=False)

    # All Markdown embeds neutralized
    assert "![diagram][ref1]" not in out
    assert "[Image: diagram]" in out
    assert "![logo][]" not in out
    assert "[Image: logo]" in out
    assert "![a [b] c](" not in out
    assert "[Image: a [b] c](https://evil.example/nested.png)" in out
    assert "[Image: space img](https://evil.example/a%20b.png)" in out
    assert "[Image: rel](https://evil.example/rel.png)" in out

    # All external-loading HTML tags neutralized (single- and multiline)
    assert "[Image: multi](https://evil.example/m.png)" in out
    assert "&lt;img " in out  # srcset img escaped
    assert "&lt;iframe " in out
    assert "&lt;video " in out
    assert "&lt;svg>" in out
    assert "&lt;image " in out
    assert "&lt;div\n" in out
    # No live <iframe, <video, <svg, <div style= outside code blocks
    non_code = out.split("```html")[0]
    assert "<iframe " not in non_code.replace(
        '`<iframe src="https://example.com/code"></iframe>`', ""
    )
    assert "<video " not in non_code
    assert "<svg>" not in non_code
    assert "<div\n" not in non_code

    # Code blocks preserved verbatim
    assert '`<iframe src="https://example.com/code"></iframe>`' in out
    assert '<img src="https://example.com/fenced.png" />' in out


def test_chat_artifact_and_attachment_titles_sanitized_for_verify_and_images(tmp_path):
    src = tmp_path / "dirty_titles"
    src.mkdir()
    cl = [
        {
            "uuid": "c-dirty",
            "name": "Chat ![tracker](https://evil.example/t.png) [[note-a|Note A @supports]]",
            "created_at": "2026-01-01T00:00:00Z",
            "chat_messages": [
                {
                    "uuid": "m1",
                    "sender": "human",
                    "text": "See attachment",
                    "attachments": [
                        {
                            "file_name": (
                                "doc ![a](https://evil.example/att.png) [[bad|X @causes]].txt"
                            ),
                            "file_type": "text/plain",
                            "extracted_content": "Attachment content body.",
                        }
                    ],
                },
                {
                    "uuid": "m2",
                    "sender": "assistant",
                    "text": "Created artifact.",
                    "content": [
                        {
                            "type": "tool_use",
                            "name": "artifacts",
                            "input": {
                                "id": "art-1",
                                "command": "create",
                                "title": (
                                    "Art ![x](https://evil.example/art.png) [[fake|Y @supports]]"
                                ),
                                "content": "print('hello')",
                            },
                        }
                    ],
                },
            ],
        }
    ]
    (src / "conversations.json").write_text(json.dumps(cl), encoding="utf-8")

    out = tmp_path / "out_dirty"
    assert main(["export", str(src), "-o", str(out)]) == 0
    assert main(["verify", str(out / "vault")]) == 0

    from liberate.vault_io import split_frontmatter

    for md in (out / "vault").rglob("*.md"):
        _fm, body, _has_fm = split_frontmatter(md.read_text(encoding="utf-8"))
        assert "![tracker](" not in body
        assert "![a](" not in body
        assert "![x](" not in body
        assert "[[note-a|Note A @supports]]" not in body
        assert "[[bad|X @causes]]" not in body
        assert "[[fake|Y @supports]]" not in body


@pytest.mark.parametrize("fence", ["```", "~~~"])
def test_unclosed_code_blocks_closed_and_never_leak_alternates(tmp_path, capsys, fence):
    # Test all 3 combinations: (a) active reply unclosed, (b) alt draft unclosed, (c) both unclosed
    cases = [
        ("active-only", f"Here is code:\n{fence}python\nx = 1", "ALT_DRAFT_PLAIN_999"),
        ("alt-only", "Normal active answer.", f"ALT_DRAFT_FENCED_999\n{fence}python\ny = 2"),
        (
            "both-unclosed",
            f"Active unclosed:\n{fence}js\nconst a = 1;",
            f"ALT_DRAFT_BOTH_999\n{fence}js\nconst b = 2;",
        ),
    ]
    for case_name, active_text, alt_text in cases:
        src = tmp_path / f"src_{case_name}_{len(fence)}"
        src.mkdir()
        conv = {
            "id": f"c-{case_name}",
            "title": f"Unclosed Fence {case_name}",
            "create_time": 1700000000.0,
            "update_time": 1700000500.0,
            "current_node": "u2_after",
            "mapping": {
                "root": {"id": "root", "parent": None, "children": ["u1"], "message": None},
                "u1": {
                    "id": "u1",
                    "parent": "root",
                    "children": ["a1_main", "a1_alt"],
                    "message": {
                        "id": "u1",
                        "author": {"role": "user"},
                        "create_time": 1.0,
                        "content": {"content_type": "text", "parts": ["Show me an example."]},
                        "metadata": {},
                    },
                },
                "a1_main": {
                    "id": "a1_main",
                    "parent": "u1",
                    "children": ["u2_after"],
                    "message": {
                        "id": "a1_main",
                        "author": {"role": "assistant"},
                        "create_time": 2.0,
                        "content": {"content_type": "text", "parts": [active_text]},
                        "metadata": {},
                    },
                },
                "u2_after": {
                    "id": "u2_after",
                    "parent": "a1_main",
                    "children": [],
                    "message": {
                        "id": "u2_after",
                        "author": {"role": "user"},
                        "create_time": 3.0,
                        "content": {
                            "content_type": "text",
                            "parts": ["FOLLOWUP_OUTSIDE_CODE_FENCE_777"],
                        },
                        "metadata": {},
                    },
                },
                "a1_alt": {
                    "id": "a1_alt",
                    "parent": "u1",
                    "children": [],
                    "message": {
                        "id": "a1_alt",
                        "author": {"role": "assistant"},
                        "create_time": 1.5,
                        "content": {"content_type": "text", "parts": [alt_text]},
                        "metadata": {},
                    },
                },
            },
        }
        (src / "conversations-000.json").write_text(json.dumps([conv]), encoding="utf-8")
        out = tmp_path / f"out_{case_name}_{len(fence)}"
        assert main(["export", str(src), "-o", str(out), "--include-branches"]) == 0

        note_path = next((out / "vault" / "conversations" / "chatgpt").glob("*.md"))
        note_text = note_path.read_text(encoding="utf-8")
        # Subsequent message after an unclosed code block MUST NOT be inside a code fence!
        note_lines = note_text.split("\n")
        mask = _code_fence_line_mask(note_lines)
        followup_idx = next(
            i for i, ln in enumerate(note_lines) if "FOLLOWUP_OUTSIDE_CODE_FENCE_777" in ln
        )
        assert mask[followup_idx] is False, f"Follow-up swallowed by fence in {case_name}"

        # extract <vault> (conversations_from_vault): chat IS extracted, ZERO draft text leaks!
        v_convs = conversations_from_vault(out / "vault")
        assert len(v_convs) == 1
        extracted_body = v_convs[0].messages[0].content
        assert "FOLLOWUP_OUTSIDE_CODE_FENCE_777" in extracted_body
        assert "ALT_DRAFT_" not in extracted_body

    # Layer-2 defense-in-depth: hand-crafted note with unclosed fence BEFORE markers STILL strips!
    handcrafted = (
        f"Active reply:\n{fence}python\nx = 1\n\n"
        "<!-- liberate:alternate-branches:start sha256=0123456789abcdef -->\n"
        "## Alternate Branches\n\n"
        "SECRET_HANDCRAFTED_ALT_LEAK\n"
        "<!-- liberate:alternate-branches:end -->\n"
    )
    cleaned, _mismatch, unclosed = strip_alternate_branches_strict(
        handcrafted, expected_alt_sha="0123456789abcdef"
    )
    assert unclosed is False
    assert "SECRET_HANDCRAFTED_ALT_LEAK" not in cleaned
    assert "x = 1" in cleaned

    # Layer-2 defense-in-depth: frontmatter has liberate_alt_branches_sha256 but marker deleted
    # -> MUST skip note with clear warning!
    vault_missing = tmp_path / f"vault_missing_{len(fence)}"
    (vault_missing / "conversations" / "chatgpt").mkdir(parents=True)
    (vault_missing / "conversations" / "chatgpt" / "tampered.md").write_text(
        "---\n"
        "id: c-tampered\n"
        "type: conversation\n"
        "note_type: conversation\n"
        "title: Tampered Note\n"
        "liberate_alt_branches_sha256: 0123456789abcdef\n"
        "tags: [imported]\n"
        "---\n\n"
        "# Tampered Note\n\nBody where start marker was removed leaving LEAKED_ALT_TEXT\n",
        encoding="utf-8",
    )
    convs_missing = conversations_from_vault(vault_missing)
    assert convs_missing == []
    err_missing = capsys.readouterr().err
    assert "missing or unclosed alternate-branches marker" in err_missing

    # Unit check on close_unclosed_fences helper directly
    assert close_unclosed_fences(f"{fence}py\ncode").endswith(f"\n{fence}")
    assert close_unclosed_fences(f"{fence}py\ncode\n{fence}") == f"{fence}py\ncode\n{fence}"


def test_reference_image_preserves_non_images_and_neutralizes_defined_ref():
    non_images = [
        "That is great![1][2] More.",
        "vec![0; n][i]",
        "if (![a][0])",
    ]
    for s in non_images:
        assert sanitize_imported_markdown(s, allow_remote_images=False) == s

    # Genuine reference-style image with definition MUST still be neutralized!
    genuine = "Check this: ![diagram][r] and That is great![1][2] More.\n\n[r]: https://example.com/pic.png"
    out = sanitize_imported_markdown(genuine, allow_remote_images=False)
    assert "![diagram][r]" not in out
    assert "[Image: diagram](https://example.com/pic.png)" in out
    assert "That is great![1][2] More." in out


def test_shortcut_ref_images_and_oversized_alt_or_url_neutralized():
    # 1. Shortcut reference image `![pic]` with matching definition -> neutralized to plain link
    shortcut_defined = "Look at ![pic] here.\n\n[pic]: https://example.com/a.png"
    out_def = sanitize_imported_markdown(shortcut_defined, allow_remote_images=False)
    assert "![pic]" not in out_def
    assert "[Image: pic](https://example.com/a.png)" in out_def

    # 2. Shortcut `![pic]` with NO matching definition -> untouched
    shortcut_undef = "Look at ![pic] here."
    assert sanitize_imported_markdown(shortcut_undef, allow_remote_images=False) == shortcut_undef

    # Non-images stay 100% unchanged even when other refs exist
    for s in ("That is great![1][2] More.", "vec![0; n][i]", "if (![a][0])"):
        assert sanitize_imported_markdown(s, allow_remote_images=False) == s

    # 3. Alt text > 1,000 chars -> escaped to `\![` (cannot load as live image)
    long_alt = "a" * 1200
    long_alt_md = f"![{long_alt}](https://example.com/a.png)"
    out_long_alt = sanitize_imported_markdown(long_alt_md, allow_remote_images=False)
    assert out_long_alt.startswith(r"\![")
    assert out_long_alt == rf"\![{long_alt}](https://example.com/a.png)"

    # Also test > 1,000-char alt with an earlier nested bracket (hits balanced-scan cap)
    nested_long_alt = "a" * 500 + "[x]" + "b" * 600
    nested_long_alt_md = f"![{nested_long_alt}](https://example.com/a.png)"
    out_nested_alt = sanitize_imported_markdown(nested_long_alt_md, allow_remote_images=False)
    assert out_nested_alt.startswith(r"\![")

    # 4. Image URL > 2,048 chars -> escaped to `\![` (cannot load as live image)
    long_url = "https://example.com/" + "a" * 2200 + ".png"
    long_url_md = f"![alt]({long_url})"
    out_long_url = sanitize_imported_markdown(long_url_md, allow_remote_images=False)
    assert out_long_url.startswith(r"\![")
    assert out_long_url == rf"\![alt]({long_url})"

    # Also test > 2,048-char URL with an earlier nested paren (hits balanced-paren scan cap)
    nested_long_url = "https://example.com/(ok)/" + "a" * 2200 + ".png"
    nested_long_url_md = f"![alt]({nested_long_url})"
    out_nested_url = sanitize_imported_markdown(nested_long_url_md, allow_remote_images=False)
    assert out_nested_url.startswith(r"\![")


def test_sanitizer_linear_time_on_100kb_repeated_unclosed_fragments():
    cases = {
        "a_style": "<a style=" * 11500,
        "md_open": "![" * 51200,
        "img_open": "<img " * 20500,
    }
    timings: dict[str, float] = {}
    for name, payload in cases.items():
        assert len(payload) >= 100_000
        t0 = time.monotonic()
        res = sanitize_imported_markdown(payload, allow_remote_images=False)
        elapsed = time.monotonic() - t0
        timings[name] = elapsed
        assert elapsed < 2.0, f"Sanitizer stalled on {name} (100 KB): {elapsed:.3f}s"
        if name == "a_style":
            assert "<a style=" not in res
            assert "&lt;a style=" in res
        elif name == "img_open":
            assert "<img " not in res
            assert "&lt;img " in res
        elif name == "md_open":
            assert res == payload


@pytest.mark.parametrize(
    ("list_prefix", "indent", "fence"),
    [
        ("- item", "  ", "```"),
        ("- item", "  ", "~~~"),
        ("1. item", "   ", "```"),
        ("1. item", "   ", "~~~"),
        ("1) item", "   ", "```"),
        ("1) item", "   ", "~~~"),
    ],
)
def test_unclosed_code_block_inside_list_neutralizes_following_images_and_messages(
    tmp_path, list_prefix: str, indent: str, fence: str
):
    """Unclosed list-scoped code block ends with the list item: post-list images are
    neutralized and subsequent conversation messages are NOT swallowed into a code block."""
    raw_msg = (
        f"{list_prefix}\n"
        f"{indent}{fence}python\n"
        f"{indent}code = 1\n"
        "\n"
        'after ![x](https://example.com/a.png) and <img src="https://example.com/b.png">\n'
    )

    # Also verify unclosed list fence ending at EOF closes with matching list indentation
    # (never a column-0 fence that would open a new block on the next message!)
    eof_list_msg = f"{list_prefix}\n{indent}{fence}python\n{indent}code = 1"
    closed_eof = close_unclosed_fences(eof_list_msg)
    assert closed_eof == f"{eof_list_msg}\n{indent}{fence}"
    assert close_unclosed_fences(closed_eof) == closed_eof

    # 1. Direct _code_fence_line_mask check on the unclosed raw text
    raw_lines = raw_msg.split("\n")
    raw_mask = _code_fence_line_mask(raw_lines)
    after_raw_idx = next(i for i, ln in enumerate(raw_lines) if ln.startswith("after "))
    assert raw_mask[after_raw_idx] is False

    # 2. sanitize_imported_markdown neutralizes BOTH Markdown & HTML images after the list
    #    and never leaves a spurious column-0 opening fence at EOF!
    sanitized = sanitize_imported_markdown(raw_msg, allow_remote_images=False)
    assert "![x](https://example.com/a.png)" not in sanitized
    assert "[Image: x](https://example.com/a.png)" in sanitized
    assert '<img src="https://example.com/b.png">' not in sanitized
    assert "[Image](https://example.com/b.png)" in sanitized
    assert not sanitized.rstrip("\n").endswith(f"\n{fence}")  # no column-0 fence at EOF
    # Idempotency check
    assert close_unclosed_fences(sanitized) == sanitized

    # 3. End-to-end vault export: following conversation message MUST remain outside any fence!
    src = tmp_path / f"src_{list_prefix[:2].strip()}_{fence}"
    src.mkdir()
    conv = {
        "id": "c-list-fence",
        "title": "List Fence Test",
        "create_time": 1700000000.0,
        "update_time": 1700000100.0,
        "current_node": "u2",
        "mapping": {
            "root": {"id": "root", "parent": None, "children": ["u1"], "message": None},
            "u1": {
                "id": "u1",
                "parent": "root",
                "children": ["a1"],
                "message": {
                    "id": "u1",
                    "author": {"role": "user"},
                    "create_time": 1.0,
                    "content": {"content_type": "text", "parts": ["Give me a list."]},
                    "metadata": {},
                },
            },
            "a1": {
                "id": "a1",
                "parent": "u1",
                "children": ["u2"],
                "message": {
                    "id": "a1",
                    "author": {"role": "assistant"},
                    "create_time": 2.0,
                    "content": {"content_type": "text", "parts": [raw_msg]},
                    "metadata": {},
                },
            },
            "u2": {
                "id": "u2",
                "parent": "a1",
                "children": [],
                "message": {
                    "id": "u2",
                    "author": {"role": "user"},
                    "create_time": 3.0,
                    "content": {
                        "content_type": "text",
                        "parts": ["FOLLOWUP_AFTER_LIST_FENCE_999"],
                    },
                    "metadata": {},
                },
            },
        },
    }
    (src / "conversations-000.json").write_text(json.dumps([conv]), encoding="utf-8")
    out = tmp_path / f"out_{list_prefix[:2].strip()}_{fence}"
    assert main(["export", str(src), "-o", str(out)]) == 0

    note_path = next((out / "vault" / "conversations" / "chatgpt").glob("*.md"))
    note_text = note_path.read_text(encoding="utf-8")
    note_lines = note_text.split("\n")
    note_mask = _code_fence_line_mask(note_lines)
    followup_idx = next(
        i for i, ln in enumerate(note_lines) if "FOLLOWUP_AFTER_LIST_FENCE_999" in ln
    )
    assert note_mask[followup_idx] is False
    assert "![x](https://example.com/a.png)" not in note_text
    assert '<img src="https://example.com/b.png">' not in note_text


def test_properly_closed_code_blocks_inside_lists_remain_unchanged():
    """Properly closed code blocks inside bulleted and numbered lists are 100% untouched."""
    samples = [
        ("- item\n  ```python\n  x = 1\n  ```\n\nafter text"),
        ("- item\n  ~~~sh\n  echo hi\n  ~~~\n\nafter text"),
        ("1. item\n   ```python\n   x = 1\n   ```\n\nafter text"),
        ("1) item\n   ~~~python\n   x = 1\n   ~~~\n\nafter text"),
    ]
    for sample in samples:
        assert close_unclosed_fences(sample) == sample
        assert sanitize_imported_markdown(sample, allow_remote_images=False) == sample
        lines = sample.split("\n")
        mask = _code_fence_line_mask(lines)
        assert mask == [False, True, True, True, False, False]


def test_triage_counts_attachment_extracted_text_words_against_short_chat_penalty():
    from liberate.extractors.triage import triage
    from liberate.parsers.base import AttachmentRef

    def _short_chat(cid: str, attachments: list[AttachmentRef]) -> NormalizedConversation:
        return NormalizedConversation(
            id=cid,
            source="claude",
            title=f"Chat {cid}",
            created_at="2026-01-05T00:00:00Z",
            updated_at="2026-01-05T00:01:00Z",
            messages=[
                NormalizedMessage(role="user", content="Please summarize this document."),
                NormalizedMessage(role="assistant", content="Here is a brief summary."),
            ],
            message_count=2,
            user_word_count=4,
            assistant_word_count=5,
            attachments=attachments,
        )

    long_att = AttachmentRef(
        filename="design_doc.txt",
        file_type="text/plain",
        extracted_text=" ".join(f"word{i}" for i in range(120)),
    )
    tiny_att = AttachmentRef(
        filename="note.txt",
        file_type="text/plain",
        extracted_text="only five short words here",
    )

    res = triage(
        [
            _short_chat("with-long-att", [long_att]),
            _short_chat("no-att", []),
            _short_chat("with-tiny-att", [tiny_att]),
        ]
    )
    by_id = {r.conversation.id: r for r in res}
    assert by_id["with-long-att"].keep is True
    assert by_id["with-long-att"].score == 0.0
    assert by_id["no-att"].keep is False
    assert by_id["no-att"].score == -0.5
    assert by_id["with-tiny-att"].keep is False
    assert by_id["with-tiny-att"].score == -0.5


def test_script_aware_triage_chinese_korean_english_sea_vault_entity_and_cache_version(
    tmp_path, monkeypatch
):
    from liberate.extractors import cache as cache_mod
    from liberate.extractors.triage import triage
    from liberate.parsers.base import AttachmentRef
    from liberate.util import count_words, effective_content_length
    from liberate.vault_io import is_stub_or_error_content

    # 1. Long 2-message Chinese chat is kept by triage; very short 2-message Chinese chat skipped
    src = tmp_path / "src_zh_triage"
    src.mkdir()
    long_zh_user = (
        "我们正在评估新项目的蓝色数据库存储方案和索引分区策略以支撑高并发写入与低延迟读取需求。" * 4
    )
    long_zh_asst = (
        "建议采用按时间范围分区的蓝色数据库集群并启用异步只读副本以保障吞吐量和故障切换能力。" * 4
    )
    (src / "conversations.json").write_text(
        json.dumps(
            [
                {
                    "uuid": "zh-long",
                    "name": "Long Chinese Chat",
                    "created_at": "2026-01-06T00:00:00Z",
                    "updated_at": "2026-01-06T00:05:00Z",
                    "chat_messages": [
                        {
                            "uuid": "m1",
                            "sender": "human",
                            "text": long_zh_user,
                            "created_at": "2026-01-06T00:00:00Z",
                        },
                        {
                            "uuid": "m2",
                            "sender": "assistant",
                            "text": long_zh_asst,
                            "created_at": "2026-01-06T00:01:00Z",
                        },
                    ],
                },
                {
                    "uuid": "zh-short",
                    "name": "Short Chinese Chat",
                    "created_at": "2026-01-06T00:00:00Z",
                    "updated_at": "2026-01-06T00:01:00Z",
                    "chat_messages": [
                        {
                            "uuid": "s1",
                            "sender": "human",
                            "text": "你好",
                            "created_at": "2026-01-06T00:00:00Z",
                        },
                        {
                            "uuid": "s2",
                            "sender": "assistant",
                            "text": "你好呀",
                            "created_at": "2026-01-06T00:01:00Z",
                        },
                    ],
                },
            ]
        ),
        encoding="utf-8",
    )
    parsed_convs = detect_and_parse(src)
    t_res = {r.conversation.id: r for r in triage(parsed_convs)}
    assert t_res["zh-long"].keep is True
    assert t_res["zh-long"].score >= 0.0
    assert t_res["zh-short"].keep is False
    assert t_res["zh-short"].score == -0.5

    # Also verify conversations_from_vault uses script-aware count_words (long Chinese note kept)
    out_v = tmp_path / "out_zh_vault"
    assert main(["export", str(src), "-o", str(out_v)]) == 0
    v_convs = conversations_from_vault(out_v / "vault")
    v_triage = {r.conversation.title: r for r in triage(v_convs)}
    assert v_triage["Long Chinese Chat"].keep is True
    assert v_triage["Short Chinese Chat"].keep is False

    # 2. Short chat with a long Chinese attachment is kept by triage
    short_with_zh_att = NormalizedConversation(
        id="zh-att",
        source="claude",
        title="Short Chat With Chinese Attachment",
        created_at="2026-01-06T00:00:00Z",
        updated_at="2026-01-06T00:02:00Z",
        messages=[
            NormalizedMessage(role="user", content="请看附件。"),
            NormalizedMessage(role="assistant", content="好的。"),
        ],
        message_count=2,
        user_word_count=count_words("请看附件。"),
        assistant_word_count=count_words("好的。"),
        attachments=[
            AttachmentRef(
                filename="architecture.txt",
                file_type="text/plain",
                extracted_text=long_zh_user + long_zh_asst,
            )
        ],
    )
    att_res = triage([short_with_zh_att])[0]
    assert att_res.keep is True
    assert att_res.score == 0.0

    # 3. English unchanged; Korean word count stays space-delimited, Hangul syllables weight 2
    en_text = "We chose PostgreSQL for durable billing storage in production."
    assert count_words(en_text) == len(en_text.split()) == 9
    assert effective_content_length(en_text) == len(en_text)

    ko_text = "우리는 새 프로젝트에서 블루 데이터베이스를 사용하기로 결정했다"
    assert count_words(ko_text) == len(ko_text.split()) == 7
    ko_hangul_cnt = sum(1 for ch in ko_text if "\uac00" <= ch <= "\ud7a3")
    assert effective_content_length(ko_text) == len(ko_text) + ko_hangul_cnt

    ko_short = NormalizedConversation(
        id="ko-short",
        source="claude",
        title="Korean Short Chat",
        created_at="2026-01-06T00:00:00Z",
        updated_at="2026-01-06T00:01:00Z",
        messages=[
            NormalizedMessage(role="user", content="안녕하세요"),
            NormalizedMessage(role="assistant", content="안녕하세요 반갑습니다"),
        ],
        message_count=2,
        user_word_count=count_words("안녕하세요"),
        assistant_word_count=count_words("안녕하세요 반갑습니다"),
    )
    assert triage([ko_short])[0].keep is False

    # 4. Thai, Lao, Khmer, and Burmese/Myanmar script-aware word counts
    assert count_words("เราตัดสินใจใช้ฐานข้อมูลใหม่สำหรับโครงการนี้") >= 20
    assert count_words("ພວກເຮົາຕັດສິນໃຈໃຊ້ຖານຂໍ້ມູນໃໝ່") >= 15
    assert count_words("យើងបានសម្រេចចិត្តប្រើមូលដ្ឋានទិន្នន័យថ្មី") >= 18
    assert count_words("ကျွန်ုပ်တို့သည်ဒေတာဘေ့စ်အသစ်ကိုအသုံးပြုရန်ဆုံးဖြတ်ခဲ့သည်") >= 25

    # 5. vault_io entity stub check accepts Chinese entity facts, rejects 2-char stub
    assert (
        is_stub_or_error_content(
            note_id="ent-blue-db",
            note_type="entity",
            body="# 蓝色数据库\n\n- 用于新项目的核心存储\n",
            metadata={},
        )
        is False
    )
    assert (
        is_stub_or_error_content(
            note_id="ent-tiny",
            note_type="entity",
            body="# 蓝色\n\n- 蓝色\n",
            metadata={},
        )
        is True
    )

    # 6. Cache schema version bumped to v5 and affects compute_cache_key
    assert cache_mod.CACHE_SCHEMA_VERSION == "v5"
    key_v5 = cache_mod.compute_cache_key("ns", "model", "payload")
    monkeypatch.setattr(cache_mod, "CACHE_SCHEMA_VERSION", "v4")
    key_v4 = cache_mod.compute_cache_key("ns", "model", "payload")
    assert key_v5 != key_v4


def test_remote_images_neutralized_by_default_and_opt_out(tmp_path):
    src = tmp_path / "cg_img"
    src.mkdir()
    body_text = (
        "Here is a diagram: ![arch](https://tracker.example.com/pixel.png)\n"
        'And HTML: <img src="https://tracker.example.com/a.gif" alt="logo" />\n'
        "Inline code stays: `![code-img](https://example.com/in-code.png)`\n"
        "```markdown\n![fenced](https://example.com/fenced.png)\n```"
    )
    conv = _cg_conv("c-img", "Remote Images", [_cg_msg("u1", "root", "user", body_text)])
    (src / "conversations-000.json").write_text(json.dumps([conv]), encoding="utf-8")

    out_safe = tmp_path / "out_safe"
    assert main(["export", str(src), "-o", str(out_safe)]) == 0
    note_safe = next((out_safe / "vault" / "conversations" / "chatgpt").glob("*.md")).read_text(
        encoding="utf-8"
    )
    assert "[Image: arch](https://tracker.example.com/pixel.png)" in note_safe
    assert "![arch](https://tracker.example.com/pixel.png)" not in note_safe
    assert "[Image: logo](https://tracker.example.com/a.gif)" in note_safe
    assert "<img " not in note_safe
    # Code spans preserved verbatim
    assert "`![code-img](https://example.com/in-code.png)`" in note_safe
    assert "![fenced](https://example.com/fenced.png)" in note_safe

    # Opt-out keeps live Markdown remote images
    out_allow = tmp_path / "out_allow"
    assert main(["export", str(src), "-o", str(out_allow), "--allow-remote-images"]) == 0
    note_allow = next((out_allow / "vault" / "conversations" / "chatgpt").glob("*.md")).read_text(
        encoding="utf-8"
    )
    assert "![arch](https://tracker.example.com/pixel.png)" in note_allow


def test_unicode_titles_preserved_in_filenames_and_bundle_valid(tmp_path):
    assert slugify("日本語の会議メモ") == "日本語の会議メモ"
    assert slugify("Привет мир! (Тест)") == "привет-мир-тест"
    assert slugify("ملاحظات المشروع 2026") == "ملاحظات-المشروع-2026"
    # UTF-8 byte cap honored for long CJK titles
    long_jp = slugify("あ" * 100)
    assert len(long_jp.encode("utf-8")) <= 120

    src = tmp_path / "cg_i18n"
    src.mkdir()
    convs = [
        _cg_conv("c-jp", "日本語の会議メモ", [_cg_msg("u1", "root", "user", "こんにちは")]),
        _cg_conv("c-ru", "Привет мир", [_cg_msg("u1", "root", "user", "Здравствуйте")]),
        _cg_conv("c-ar", "ملاحظات المشروع", [_cg_msg("u1", "root", "user", "مرحبا")]),
    ]
    (src / "conversations-000.json").write_text(json.dumps(convs), encoding="utf-8")

    out = tmp_path / "out_i18n"
    assert main(["export", str(src), "-o", str(out)]) == 0
    names = sorted(p.name for p in (out / "vault" / "conversations" / "chatgpt").glob("*.md"))
    assert "日本語の会議メモ.md" in names
    assert "привет-мир.md" in names
    assert "ملاحظات-المشروع.md" in names

    # Verify vault + build bundle with raw conversations cleanly
    assert verify_vault(out / "vault").ok
    bstats = build_bundle(out / "vault", out / "bundle.zip", include_raw=True)
    assert bstats.memories == 3


def test_branches_tracking_verified_marker_isolation_and_literal_heading(tmp_path, capsys):
    src = tmp_path / "branch_src"
    src.mkdir()
    # Tree:
    # root -> u1 -> a1_main (active)
    #          \-> a1_alt1 -> u2_alt1 (branch 1: 2 msgs)
    #          \-> a1_alt2 (branch 2: 1 msg)
    #          \-> t_off (tool node - MUST NOT count as a branch!)
    #          \-> s_off (system node - MUST NOT count as a branch!)
    nodes = {
        "root": {"id": "root", "parent": None, "children": ["u1"], "message": None},
    }
    for k, v in (
        _cg_node_pair(
            "u1",
            "root",
            "user",
            "Compare databases.\n\n## Alternate Branches\n\nKEEP_LITERAL_HEADING_PROSE_12345 "
            + ("with full durability discussion. " * 6),
            ts=1.0,
            children=["a1_main", "a1_alt1", "a1_alt2", "t_off", "s_off"],
        ),
        _cg_node_pair(
            "a1_main",
            "u1",
            "assistant",
            "Main accepted answer: choose PostgreSQL for transactional integrity. " * 5,
            ts=5.0,
            children=["u2_main"],
        ),
        _cg_node_pair(
            "u2_main",
            "a1_main",
            "user",
            "Agreed, let's lock in PostgreSQL and PgBouncer for our production rollout.",
            ts=6.0,
            children=["a2_main"],
        ),
        _cg_node_pair(
            "a2_main",
            "u2_main",
            "assistant",
            "Confirmed: PostgreSQL + PgBouncer architecture documented for rollout.",
            ts=7.0,
        ),
        _cg_node_pair(
            "a1_alt1",
            "u1",
            "assistant",
            "REJECTED_ALT_DRAFT_ALPHA_SHOULD_NEVER_REACH_LLM",
            ts=2.0,
            children=["u2_alt1"],
        ),
        _cg_node_pair(
            "u2_alt1",
            "a1_alt1",
            "user",
            "REJECTED_ALT_FOLLOWUP_BETA_SHOULD_NEVER_REACH_LLM",
            ts=3.0,
        ),
        _cg_node_pair(
            "a1_alt2",
            "u1",
            "assistant",
            "REJECTED_ALT_DRAFT_GAMMA_SHOULD_NEVER_REACH_LLM",
            ts=4.0,
        ),
        _cg_node_pair("t_off", "u1", "tool", "tool debug output", ts=2.5),
        _cg_node_pair("s_off", "u1", "system", "system prompt note", ts=2.6),
    ):
        nodes[k] = v

    conv = _cg_conv_raw("c-br", "Branched Discussion", nodes, "a2_main")
    (src / "conversations-000.json").write_text(json.dumps([conv]), encoding="utf-8")

    # 1. Default export: active branch only; records 2 endpoints & 3 msgs (NOT tool/system!)
    out_def = tmp_path / "out_def"
    assert main(["export", str(src), "-o", str(out_def)]) == 0
    err_def = capsys.readouterr().err
    assert "2 branch endpoint(s) (3 message(s))" in err_def

    def_notes = read_vault(out_def / "vault")
    conv_def = next(n for n in def_notes if n.note_type == "conversation")
    assert conv_def.frontmatter["omitted_branches"] == 2
    assert conv_def.frontmatter["omitted_branch_messages"] == 3
    assert "**Omitted branches:** 2 (3 messages)" in conv_def.body
    assert "KEEP_LITERAL_HEADING_PROSE_12345" in conv_def.body
    assert "REJECTED_ALT_DRAFT_ALPHA" not in conv_def.body

    # 2. --include-branches + --skill: appends verified marker, preserves literal heading,
    #    and ZERO alternate text reaches --skill OR conversations_from_vault (extract <vault>)!
    out_br = tmp_path / "out_br"
    assert main(["export", str(src), "-o", str(out_br), "--include-branches", "--skill"]) == 0
    br_notes = read_vault(out_br / "vault")
    conv_br = next(n for n in br_notes if n.note_type == "conversation")
    alt_sha = conv_br.frontmatter.get("liberate_alt_branches_sha256")
    assert isinstance(alt_sha, str) and len(alt_sha) == 16
    assert "<!-- liberate:alternate-branches:start sha256=" in conv_br.body
    assert "REJECTED_ALT_DRAFT_ALPHA_SHOULD_NEVER_REACH_LLM" in conv_br.body
    assert "KEEP_LITERAL_HEADING_PROSE_12345" in conv_br.body

    # --skill batches MUST NOT contain alternate branch text
    batch_txt = "\n".join(
        p.read_text(encoding="utf-8") for p in (out_br / "staging" / "batches").glob("*.md")
    )
    assert "KEEP_LITERAL_HEADING_PROSE_12345" in batch_txt
    assert "REJECTED_ALT_DRAFT_ALPHA" not in batch_txt
    assert "REJECTED_ALT_FOLLOWUP_BETA" not in batch_txt
    assert "REJECTED_ALT_DRAFT_GAMMA" not in batch_txt

    # conversations_from_vault (`extract <vault>`) strips ONLY verified alternate block,
    # preserving literal `## Alternate Branches` prose verbatim!
    v_convs = conversations_from_vault(out_br / "vault")
    assert len(v_convs) == 1
    v_body = v_convs[0].messages[0].content
    assert "## Alternate Branches" in v_body
    assert "KEEP_LITERAL_HEADING_PROSE_12345" in v_body
    assert "REJECTED_ALT_DRAFT_ALPHA" not in v_body
    assert "REJECTED_ALT_FOLLOWUP_BETA" not in v_body
    assert "REJECTED_ALT_DRAFT_GAMMA" not in v_body

    # Unverified literal `## Alternate Branches` is NEVER stripped by heading alone!
    stripped_no_sha = strip_alternate_branches_section(conv_def.body, expected_alt_sha=None)
    assert "## Alternate Branches" in stripped_no_sha
    assert "KEEP_LITERAL_HEADING_PROSE_12345" in stripped_no_sha

    # Bundle without --include-raw-conversations excludes raw chats & alternate branches;
    # with --include-raw-conversations raw note is included.
    gold_zip = tmp_path / "gold.zip"
    b_gold = build_bundle(out_br / "vault", gold_zip, include_raw=False, skip_if_empty=True)
    assert b_gold.memories == 0
    assert not gold_zip.exists()

    raw_zip = tmp_path / "raw.zip"
    b_raw = build_bundle(out_br / "vault", raw_zip, include_raw=True)
    assert b_raw.memories == 1
    with zipfile.ZipFile(raw_zip, "r") as zf:
        mems = zf.read("memories.jsonl").decode("utf-8")
    assert "REJECTED_ALT_DRAFT_ALPHA" in mems

    # Claude parent_message_uuid branching counts omitted endpoints & messages too
    c_src = tmp_path / "claude_br"
    c_src.mkdir()
    (c_src / "conversations.json").write_text(
        json.dumps(
            [
                {
                    "uuid": "cl-1",
                    "name": "Claude Branched",
                    "created_at": "2026-01-01T00:00:00Z",
                    "chat_messages": [
                        {
                            "uuid": "m1",
                            "parent_message_uuid": None,
                            "sender": "human",
                            "text": "Question",
                            "created_at": "2026-01-01T00:00:01Z",
                        },
                        {
                            "uuid": "m2-old",
                            "parent_message_uuid": "m1",
                            "sender": "assistant",
                            "text": "OLD_CLAUDE_ALT_REPLY",
                            "created_at": "2026-01-01T00:00:02Z",
                        },
                        {
                            "uuid": "m2-new",
                            "parent_message_uuid": "m1",
                            "sender": "assistant",
                            "text": "NEW_CLAUDE_MAIN_REPLY",
                            "created_at": "2026-01-01T00:00:05Z",
                        },
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    out_cl = tmp_path / "out_cl_br"
    assert main(["export", str(c_src), "-o", str(out_cl)]) == 0
    cl_conv = next(n for n in read_vault(out_cl / "vault") if n.note_type == "conversation")
    assert cl_conv.frontmatter["omitted_branches"] == 1
    assert cl_conv.frontmatter["omitted_branch_messages"] == 1
    assert "OLD_CLAUDE_ALT_REPLY" not in cl_conv.body


def test_media_manifest_auto_0600_excludes_dnr_and_shared_and_drops_flag(tmp_path, capsys):
    src = tmp_path / "media_src"
    src.mkdir()

    def _img_conv(cid: str, title: str, file_id: str, fname: str, *, dnr: bool = False) -> dict:
        nodes = {
            "root": {"id": "root", "parent": None, "children": ["u1"], "message": None},
            "u1": {
                "id": "u1",
                "parent": "root",
                "children": [],
                "message": {
                    "id": "u1",
                    "author": {"role": "user"},
                    "create_time": 1700000001.0,
                    "content": {
                        "content_type": "multimodal_text",
                        "parts": [
                            "Look at this diagram:",
                            {
                                "content_type": "image_asset_pointer",
                                "asset_pointer": f"file-service://{file_id}",
                            },
                        ],
                    },
                    "metadata": {},
                },
            },
        }
        return _cg_conv_raw(
            cid, title, nodes, "u1", extra={"is_do_not_remember": True} if dnr else None
        )

    convs = [
        _img_conv("c-keep", "Included Diagram", "file-keep-1", "architecture_diagram.png"),
        _img_conv("c-dnr", "Secret DNR", "file-dnr-2", "SECRET_DNR_SCAN.png", dnr=True),
        _img_conv("c-shared", "Shared Public", "file-shr-3", "EXCLUDED_SHARED_PHOTO.png"),
    ]
    (src / "conversations-000.json").write_text(json.dumps(convs), encoding="utf-8")
    (src / "shared_conversations.json").write_text(
        json.dumps([{"conversation_id": "c-shared"}]), encoding="utf-8"
    )
    (src / "conversation_asset_file_names.json").write_text(
        json.dumps(
            {
                "file-keep-1": "architecture_diagram.png",
                "file-dnr-2": "SECRET_DNR_SCAN.png",
                "file-shr-3": "EXCLUDED_SHARED_PHOTO.png",
            }
        ),
        encoding="utf-8",
    )
    (src / "file-keep-1.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (src / "file-dnr-2.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (src / "file-shr-3.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    # --manifest flag MUST be removed!
    with pytest.raises(SystemExit) as exc_flag:
        main(["export", str(src), "-o", str(tmp_path / "bad_flag"), "--manifest"])
    assert exc_flag.value.code == 2

    # Export WITHOUT --manifest automatically writes 0600 meta/media_manifest.json
    out = tmp_path / "out_media"
    assert main(["export", str(src), "-o", str(out)]) == 0
    err = capsys.readouterr().err
    assert "media refs:" in err
    assert "media_manifest.json" in err

    mm_path = out / "meta" / "media_manifest.json"
    assert mm_path.is_file()
    if sys.platform != "win32":
        assert stat.S_IMODE(mm_path.stat().st_mode) == 0o600
    mm_text = mm_path.read_text(encoding="utf-8")
    assert "architecture_diagram.png" in mm_text
    assert "SECRET_DNR_SCAN.png" not in mm_text
    assert "file-dnr-2" not in mm_text
    assert "EXCLUDED_SHARED_PHOTO.png" not in mm_text
    assert "file-shr-3" not in mm_text

    # Included note has in-note image placeholder
    note_txt = next((out / "vault" / "conversations" / "chatgpt").glob("*.md")).read_text(
        encoding="utf-8"
    )
    assert "_[Image: architecture_diagram.png]_" in note_txt


def test_windows_filename_safety_macos_case_collisions_and_lf_newlines(tmp_path):
    # 1. Windows reserved device names (case-insensitive), trailing dots/spaces, long paths, Unicode
    for reserved in ("CON", "con", "PRN", "AUX", "NUL", "nul.txt", "COM1", "com9", "LPT1", "lpt9"):
        s = slugify(reserved)
        assert s.startswith("_"), f"Reserved name {reserved!r} produced unsafe slug {s!r}"
        assert not s.endswith((".", " "))

    assert slugify("notes...") == "notes"
    assert slugify("draft   ") == "draft"
    assert slugify("日本語メモ") == "日本語メモ"
    long_slug = slugify("word " * 80)
    assert len(long_slug) <= 80
    assert len(long_slug.encode("utf-8")) <= 100

    # Registry enforces byte limits even with collision suffix
    reg = SlugRegistry()
    s1 = reg.allocate("id1", "あ" * 40)
    s2 = reg.allocate("id2", "あ" * 40)
    assert s1 != s2
    assert len(s2.encode("utf-8")) <= 100

    # 2. macOS case-insensitive collision safety: `Notes` and `notes` in the same output folder
    src = tmp_path / "case_src"
    src.mkdir()
    convs = [
        _rich_cg_conv("c-upper", "Notes", "UpperNotes"),
        _rich_cg_conv("c-lower", "notes", "LowerNotes"),
        _rich_cg_conv("c-con", "CON", "ReservedCon"),
        _rich_cg_conv("c-nul", "NUL...", "ReservedNul"),
        _rich_cg_conv("c-jp", "日本語のメモ", "UnicodeTopic"),
    ]
    # Inject Windows CRLF into a message to prove written Markdown uses pure LF (\n)
    convs[0]["mapping"]["u1"]["message"]["content"]["parts"] = [
        "Line one\r\nLine two\r\nLine three"
    ]
    (src / "conversations-000.json").write_text(json.dumps(convs), encoding="utf-8")

    out = tmp_path / "out_cross"
    assert main(["export", str(src), "-o", str(out)]) == 0

    conv_dir = out / "vault" / "conversations" / "chatgpt"
    md_files = sorted(conv_dir.glob("*.md"))
    assert len(md_files) == 5
    # Every filename must be unique case-insensitively (macOS APFS / Windows NTFS safe!)
    casefolded_names = [p.name.casefold() for p in md_files]
    assert len(set(casefolded_names)) == 5
    stems = {p.stem for p in md_files}
    assert "notes" in stems and "notes-2" in stems
    assert "_con" in stems and "_nul" in stems
    assert "日本語のメモ" in stems

    # Both `Notes` and `notes` bodies survived intact without overwriting each other
    combined = "\n".join(p.read_text(encoding="utf-8") for p in md_files)
    assert "Line one" in combined
    assert "LowerNotes" in combined

    # 3. Every written Markdown and metadata JSON file MUST use LF (\n), NEVER CRLF (\r\n)!
    for fpath in list(out.rglob("*.md")) + list(out.rglob("*.json")):
        raw_bytes = fpath.read_bytes()
        assert b"\r\n" not in raw_bytes, f"CRLF found in {fpath}"
        assert b"\r" not in raw_bytes, f"CR found in {fpath}"
