"""Tests for inspect, --skill mode, and composable Vault-as-IR CLI subcommands."""

from __future__ import annotations

import json
import os
import sys
import zipfile
from pathlib import Path
from unittest import mock

import pytest

from liberate.cli import main
from liberate.parsers.base import NormalizedConversation, NormalizedMessage
from liberate.util import read_api_key_file
from liberate.vault_io import read_vault
from liberate.verify import verify_vault

SYN = Path(__file__).parent / "fixtures" / "synthetic"


def test_cli_inspect_json_and_text(capsys):
    rc = main(["inspect", str(SYN / "claude"), "--min-signal", "-1", "--min-messages", "1"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Source:" in out and "claude" in out and "Estimated LLM distillation" in out

    rc_json = main(
        ["inspect", str(SYN / "claude"), "--min-signal", "-1", "--min-messages", "1", "--json"]
    )
    assert rc_json == 0
    data = json.loads(capsys.readouterr().out)
    assert data["source"] == "claude"
    assert data["kept_tier0"] >= 3
    assert data["artifacts_count"] >= 2
    assert len(data["llm_estimate"]["models"]) >= 3


def test_cli_export_dual_output_and_skill_pack(tmp_path):
    out_dir = tmp_path / "out"
    rc = main(
        [
            "export",
            str(SYN / "claude"),
            "-o",
            str(out_dir),
            "--min-signal",
            "-1",
            "--min-messages",
            "1",
            "--skill",
        ]
    )
    assert rc == 0

    # Skill mode writes vault/ + SKILL.md + staging/ WITHOUT premature penfield-bundle.zip
    vault_dir = out_dir / "vault"
    bundle_zip = out_dir / "penfield-bundle.zip"
    assert vault_dir.is_dir()
    assert not bundle_zip.exists()
    assert (vault_dir / "INDEX.md").is_file()
    assert (vault_dir / "GRAPH_REPORT.md").is_file()

    # Skill pack files created
    assert (out_dir / "SKILL.md").is_file()
    assert (out_dir / "AGENTS.md").is_file()
    progress = json.loads((out_dir / "staging" / "progress.json").read_text(encoding="utf-8"))
    assert progress["total_batches"] >= 1
    assert progress["pass2_status"] == "pending"
    batch_file = out_dir / progress["batches"][0]["path"]
    assert batch_file.is_file()
    assert "obsidian-wikilink-types" in (out_dir / "SKILL.md").read_text(encoding="utf-8")

    # Verify + bundle subcommands work cleanly on the output
    assert main(["verify", str(out_dir)]) == 0
    rebuilt = tmp_path / "rebuilt.zip"
    assert main(["bundle", str(vault_dir), "-o", str(rebuilt)]) == 0
    assert rebuilt.is_file()
    with zipfile.ZipFile(rebuilt) as zf:
        assert zf.testzip() is None


def test_cli_export_only_flags_and_top_since_filters(tmp_path):
    obs_only = tmp_path / "obs_only"
    assert (
        main(
            [
                "export",
                str(SYN / "claude"),
                "-o",
                str(obs_only),
                "--only",
                "obsidian",
                "--min-signal",
                "-1",
                "--min-messages",
                "1",
                "--top",
                "1",
            ]
        )
        == 0
    )
    assert (obs_only / "vault").is_dir()
    assert not (obs_only / "penfield-bundle.zip").exists()
    notes = [n for n in read_vault(obs_only / "vault") if not n.is_meta_note]
    convs = [n for n in notes if n.note_type in ("conversation", "design_chat")]
    tier0 = [n for n in notes if n.note_type in ("native_memory", "project", "project_doc")]
    assert len(convs) == 1
    assert len(tier0) >= 3  # Tier-0 never dropped by --top!

    pf_only = tmp_path / "pf_only"
    assert (
        main(
            [
                "export",
                str(SYN / "chatgpt"),
                "-o",
                str(pf_only),
                "--only",
                "penfield",
                "--min-signal",
                "-1",
                "--min-messages",
                "1",
            ]
        )
        == 0
    )
    assert (pf_only / "penfield-bundle.zip").is_file()
    assert not (pf_only / "vault").exists()


def test_cli_consolidate_repairs_agent_edited_vault(tmp_path):
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "a-note.md").write_text(
        "---\nid: a\ntype: fact\ntitle: A Note\ntags: [demo]\n---\n\n# A Note\n\nBody A.\n",
        encoding="utf-8",
    )
    (vault / "b-note.md").write_text(
        "---\nid: b\ntype: decision\ntitle: B Note\ntags: [Bad Tag!]\n---\n\n"
        "# B Note\n\nBuilds on [[a-note|A Note @supports]].\n",
        encoding="utf-8",
    )
    assert main(["verify", str(vault)]) == 1
    assert main(["consolidate", str(vault)]) == 0
    assert verify_vault(vault).ok


def test_cli_backwards_compatible_top_level_invocation(tmp_path):
    out_dir = tmp_path / "legacy"
    rc = main(
        [
            str(SYN / "claude"),
            "--output-dir",
            str(out_dir),
            "--min-signal",
            "-1",
            "--min-messages",
            "1",
        ]
    )
    assert rc == 0
    assert (out_dir / "vault").is_dir()
    assert not (out_dir / "penfield-bundle.zip").exists()

    out_bundle = tmp_path / "legacy_bundle"
    rc2 = main(
        [
            str(SYN / "claude"),
            "--output-dir",
            str(out_bundle),
            "--bundle",
            "--min-signal",
            "-1",
            "--min-messages",
            "1",
        ]
    )
    assert rc2 == 0
    assert (out_bundle / "vault").is_dir()
    assert (out_bundle / "penfield-bundle.zip").is_file()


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


def test_python_m_liberate_entry_point():
    import subprocess

    res = subprocess.run(
        [sys.executable, "-m", "liberate", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "export" in res.stdout


def test_skill_splits_long_artifacts_without_truncation(tmp_path):
    src = tmp_path / "long_art"
    src.mkdir()
    long_doc = "\n".join(f"LINE_{i:04d} " + ("x" * 60) for i in range(250))  # ~17,500 chars
    assert len(long_doc) > 15_000
    conv = _cg_conv(
        "c-art",
        "Long Artifact Chat",
        [
            _cg_msg(
                "u1",
                "root",
                "user",
                "We decided to architect the distributed storage specification with full details. "
                + ("Please include all operational constraints and invariants. " * 6),
                ts=1.0,
            ),
            _cg_msg(
                "a1",
                "u1",
                "assistant",
                "Here is the complete specification document with every constraint captured. "
                + ("Detailed architecture and deployment notes follow below. " * 6),
                ts=2.0,
            ),
            _cg_msg(
                "u2",
                "a1",
                "user",
                "Great, please also write the full specification into a Canvas document.",
                ts=2.5,
            ),
            _cg_msg(
                "a2",
                "u2",
                "assistant",
                "",
                ct="code",
                ts=3.0,
                recipient="canmore.create_textdoc",
                extra_content={
                    "text": json.dumps({"name": "spec.md", "type": "document", "content": long_doc})
                },
            ),
        ],
    )
    (src / "conversations-000.json").write_text(json.dumps([conv]), encoding="utf-8")

    out = tmp_path / "out_skill"
    assert main(["export", str(src), "-o", str(out), "--skill", "--batch-chars", "8000"]) == 0
    batches = sorted((out / "staging" / "batches").glob("*.md"))
    combined = "\n".join(b.read_text(encoding="utf-8") for b in batches)
    assert "LINE_0000" in combined
    assert "LINE_0125" in combined
    assert "LINE_0249" in combined
    assert "(Part 1/" in combined


def test_api_key_removed_never_echoed_and_key_file_and_prompt_hardened(tmp_path, capsys):
    secret_val = "PENFIELD_" + "SUPER_SECRET_CANARY_98765"

    for argv in (
        ["--api-key", secret_val],
        [f"--api-key={secret_val}"],
        ["push", str(tmp_path), "--api-key", secret_val],
        ["push", str(tmp_path), f"--api-key={secret_val}"],
        ["export", str(tmp_path), "--api-key", secret_val],
    ):
        with pytest.raises(SystemExit) as exc:
            main(argv)
        captured = capsys.readouterr()
        combined = f"{captured.out}\n{captured.err}\n{exc.value}"
        assert secret_val not in combined
        assert "--api-key" in combined

    # allow_abbrev=False prevents --api-key-f from abbreviating to --api-key-file
    with pytest.raises(SystemExit) as exc_abbr:
        main(["push", str(tmp_path), "--api-key-f", "somefile"])
    assert exc_abbr.value.code == 2

    # --api-key-file validation: rejects symlinks, 0644 perms, directories; accepts 0600 file
    key_file = tmp_path / "penfield.key"
    key_file.write_text(secret_val + "\n", encoding="utf-8")

    if sys.platform != "win32":
        os.chmod(key_file, 0o644)
        with pytest.raises(ValueError, match="unsafe permissions") as exc_perm:
            read_api_key_file(key_file)
        assert secret_val not in str(exc_perm.value)

        os.chmod(key_file, 0o600)
        assert read_api_key_file(key_file) == secret_val
    else:
        assert read_api_key_file(key_file) == secret_val

    link_key = tmp_path / "key.link"
    try:
        link_key.symlink_to(key_file)
    except OSError:
        if sys.platform != "win32":
            raise
    else:
        with pytest.raises(ValueError, match="symlink") as exc_sym:
            read_api_key_file(link_key)
        assert secret_val not in str(exc_sym.value)

    # Directory (non-regular file) rejected without leaking anything
    with pytest.raises(ValueError, match="regular file|Cannot open"):
        read_api_key_file(tmp_path)

    # Non-TTY refuses --api-key-prompt cleanly
    dummy_zip = tmp_path / "dummy.zip"
    dummy_zip.write_bytes(b"PK\x05\x06" + b"\x00" * 18)
    with mock.patch("sys.stdin.isatty", return_value=False):
        with pytest.raises(SystemExit) as exc_tty:
            main(["push", str(dummy_zip), "--api-key-prompt"])
    assert "TTY" in str(exc_tty.value) or "terminal" in str(exc_tty.value).lower()


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="POSIX 0600 file permissions are not enforced by Windows NTFS ACLs",
)
def test_posix_0600_api_key_file_rejection(tmp_path):
    key_file = tmp_path / "group_readable.key"
    key_file.write_text("pf_test_" + "perm_check_1234\n", encoding="utf-8")
    os.chmod(key_file, 0o640)
    with pytest.raises(ValueError, match="unsafe permissions"):
        read_api_key_file(key_file)


def test_mistyped_key_flags_never_echo_secrets(tmp_path, capsys):
    secret = "MISTYPED_" + "SECRET_TOKEN_777888"
    for argv in (
        ["push", str(tmp_path), "--api_key", secret],
        ["push", str(tmp_path), f"--apikey={secret}"],
        ["push", str(tmp_path), "--api-key-fil", secret],
        ["export", str(tmp_path), f"--foo={secret}"],
        ["--api_key", secret],
        [f"--apikey={secret}"],
    ):
        with pytest.raises(SystemExit) as exc:
            main(argv)
        assert exc.value.code == 2
        cap = capsys.readouterr()
        combined = f"{cap.out}\n{cap.err}\n{exc.value}"
        assert secret not in combined, f"Secret leaked for argv={argv}: {combined}"


def test_empty_triage_prints_actionable_min_signal_hint(tmp_path, capsys):
    """When triage filters out all N > 0 conversations, print an actionable hint."""
    src = tmp_path / "src_empty_triage"
    src.mkdir()
    convs = [
        {
            "id": f"c-triage-{i}",
            "title": f"Short Chat {i}",
            "create_time": 1700000000.0 + i * 10,
            "update_time": 1700000005.0 + i * 10,
            "current_node": "a1",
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
                        "content": {"content_type": "text", "parts": ["Hello there."]},
                        "metadata": {},
                    },
                },
                "a1": {
                    "id": "a1",
                    "parent": "u1",
                    "children": [],
                    "message": {
                        "id": "a1",
                        "author": {"role": "assistant"},
                        "create_time": 2.0,
                        "content": {"content_type": "text", "parts": ["Hi! How can I help?"]},
                        "metadata": {},
                    },
                },
            },
        }
        for i in range(2)
    ]
    (src / "conversations-000.json").write_text(json.dumps(convs), encoding="utf-8")

    # 1. export with very high --min-signal filters out all 2 conversations
    out_exp = tmp_path / "out_export"
    assert main(["export", str(src), "-o", str(out_exp), "--min-signal", "9.9"]) == 0
    err_exp = capsys.readouterr().err
    assert "All 2 conversation(s) were filtered out by triage" in err_exp
    assert "--min-signal" in err_exp
    assert "--min-messages" in err_exp

    # 2. extract (dry-run) from archive with high --min-signal prints the hint
    assert main(["extract", str(src), "--min-signal", "9.9", "--dry-run"]) == 0
    err_ext = capsys.readouterr().err
    assert "All 2 conversation(s) were filtered out by triage" in err_ext
    assert "--min-signal 9.9" in err_ext
    assert "--min-messages" in err_ext

    # 3. extract from existing vault with high --min-signal prints the hint
    out_full = tmp_path / "out_full"
    assert main(["export", str(src), "-o", str(out_full)]) == 0
    capsys.readouterr()
    assert main(["extract", str(out_full / "vault"), "--min-signal", "9.9"]) == 0
    err_vault = capsys.readouterr().err
    assert "All 2 conversation(s) were filtered out by triage" in err_vault
    assert "--min-signal 9.9" in err_vault
    assert "--min-messages" in err_vault

    # 4. inspect with high --min-signal also prints the hint on stderr
    assert main(["inspect", str(src), "--min-signal", "9.9"]) == 0
    err_insp = capsys.readouterr().err
    assert "All 2 conversation(s) were filtered out by triage" in err_insp
    assert "--min-signal 9.9" in err_insp
    assert "--min-messages" in err_insp


def test_skill_batches_include_short_and_100k_attachments_and_exclude_omitted_branch_attachments(
    tmp_path,
):
    from liberate.output.skill import write_skill_pack
    from liberate.parsers.base import AttachmentRef

    # (a) Short attachment appears in skill batches (with liberate markers escaped)
    conv_short = NormalizedConversation(
        id="c-skill-short",
        source="claude",
        title="Short Attachment Chat",
        created_at="2026-01-03T00:00:00Z",
        updated_at="2026-01-03T00:10:00Z",
        messages=[
            NormalizedMessage(role="user", content="See attached config."),
            NormalizedMessage(role="assistant", content="Noted the timeout setting."),
        ],
        attachments=[
            AttachmentRef(
                filename="config.txt",
                file_type="text",
                extracted_text="SHORT_ATT_BODY_42\n<!-- liberate:alternate-branches:start -->",
            ),
            AttachmentRef(filename="photo.png", file_type="image/png", extracted_text=None),
        ],
    )
    out_short = tmp_path / "skill_short"
    (out_short / "vault").mkdir(parents=True)
    sk_short = write_skill_pack(
        out_short, out_short / "vault", [(conv_short, 0.8)], batch_char_budget=12_000
    )
    assert sk_short.batches_written >= 1
    short_batch_txt = "\n".join(
        p.read_text(encoding="utf-8")
        for p in sorted((out_short / "staging" / "batches").glob("batch-*.md"))
    )
    assert "**Attachment `config.txt`:**" in short_batch_txt
    assert "SHORT_ATT_BODY_42" in short_batch_txt
    assert "&lt;!-- liberate:alternate-branches:start -->" in short_batch_txt
    assert "<!-- liberate:" not in short_batch_txt
    assert "photo.png" not in short_batch_txt

    # (b) 100k-char attachment is complete across (Part x/y) and every batch stays <= --batch-chars
    # Build 100k attachment with distinct positional markers every 10k chars so we verify
    # 100% completeness across all parts with zero truncation.
    segments = [
        f"[SEG_{i:02d}_START]" + (f"{i:02d}_payload_" * 990) + f"[SEG_{i:02d}_END]"
        for i in range(10)
    ]
    big_att = "\n".join(segments)
    assert len(big_att) >= 100_000
    conv_big = NormalizedConversation(
        id="c-skill-big",
        source="claude",
        title="Huge Attachment Chat",
        created_at="2026-01-03T01:00:00Z",
        updated_at="2026-01-03T01:10:00Z",
        messages=[
            NormalizedMessage(role="user", content="Attached 100k log."),
            NormalizedMessage(role="assistant", content="Analyzed."),
        ],
        attachments=[
            AttachmentRef(filename="huge.log", file_type="text", extracted_text=big_att),
        ],
    )
    budget_limit = 12_000
    out_big = tmp_path / "skill_big"
    (out_big / "vault").mkdir(parents=True)
    sk_big = write_skill_pack(
        out_big, out_big / "vault", [(conv_big, 0.9)], batch_char_budget=budget_limit
    )
    batch_files = sorted((out_big / "staging" / "batches").glob("batch-*.md"))
    assert sk_big.batches_written == len(batch_files) >= 9
    combined_big = ""
    for bf in batch_files:
        txt = bf.read_text(encoding="utf-8")
        assert len(txt) <= budget_limit, f"{bf.name} exceeded budget: {len(txt)} > {budget_limit}"
        combined_big += txt + "\n"
    assert "**Attachment `huge.log` (Part 1/" in combined_big
    for i in range(10):
        assert f"[SEG_{i:02d}_START]" in combined_big
        assert f"[SEG_{i:02d}_END]" in combined_big

    # (c) Attachment on an omitted branch does NOT appear in batches even with --include-branches
    src_claude = tmp_path / "claude_branch_att"
    src_claude.mkdir()
    claude_conv = [
        {
            "uuid": "conv-branch-att-1",
            "name": "Branched Attachment Chat",
            "created_at": "2026-01-04T00:00:00Z",
            "updated_at": "2026-01-04T00:05:00Z",
            "chat_messages": [
                {
                    "uuid": "m-u1",
                    "parent_message_uuid": None,
                    "sender": "human",
                    "text": "First prompt with active attachment.",
                    "created_at": "2026-01-04T00:00:00Z",
                    "attachments": [
                        {
                            "file_name": "active.txt",
                            "file_type": "text/plain",
                            "extracted_content": "ACTIVE_BRANCH_ATT_KEEP_777",
                        }
                    ],
                },
                {
                    "uuid": "m-a1-old",
                    "parent_message_uuid": "m-u1",
                    "sender": "assistant",
                    "text": "Rejected earlier draft.",
                    "created_at": "2026-01-04T00:01:00Z",
                    "attachments": [
                        {
                            "file_name": "rejected_draft.txt",
                            "file_type": "text/plain",
                            "extracted_content": "OMITTED_BRANCH_ATT_SECRET_999",
                        }
                    ],
                },
                {
                    "uuid": "m-a1-new",
                    "parent_message_uuid": "m-u1",
                    "sender": "assistant",
                    "text": "Accepted newer reply.",
                    "created_at": "2026-01-04T00:02:00Z",
                },
                {
                    "uuid": "m-u2-new",
                    "parent_message_uuid": "m-a1-new",
                    "sender": "human",
                    "text": "Follow-up on accepted branch.",
                    "created_at": "2026-01-04T00:03:00Z",
                },
            ],
        }
    ]
    (src_claude / "conversations.json").write_text(json.dumps(claude_conv), encoding="utf-8")
    out_branch = tmp_path / "out_branch_skill"
    assert (
        main(
            [
                "export",
                str(src_claude),
                "-o",
                str(out_branch),
                "--skill",
                "--include-branches",
                "--min-messages",
                "1",
                "--min-signal",
                "-1.0",
            ]
        )
        == 0
    )
    branch_batches = "\n".join(
        p.read_text(encoding="utf-8")
        for p in sorted((out_branch / "staging" / "batches").glob("batch-*.md"))
    )
    assert "ACTIVE_BRANCH_ATT_KEEP_777" in branch_batches
    assert "OMITTED_BRANCH_ATT_SECRET_999" not in branch_batches
    assert "rejected_draft.txt" not in branch_batches


def test_cli_canvas_warning_distinguishes_unknown_target_incomplete_and_both(tmp_path, capsys):
    # Case 1: Unknown-target update ONLY -> existing artifact stays unmarked, stderr is accurate
    src_unk = tmp_path / "src_canvas_unknown"
    src_unk.mkdir()
    conv_unk = _cg_conv(
        "c-unk",
        "Unknown Target Canvas",
        [
            _cg_msg("u1", "root", "user", "Create doc."),
            _cg_msg(
                "c1",
                "u1",
                "assistant",
                "",
                ct="code",
                extra_content={"text": json.dumps({"name": "real_doc", "content": "SAFE_BODY_V1"})},
                recipient="canmore.create_textdoc",
            ),
            _cg_msg(
                "u_miss",
                "c1",
                "assistant",
                "",
                ct="code",
                extra_content={
                    "text": json.dumps(
                        {
                            "name": "unknown-target-doc",
                            "updates": [{"pattern": "a", "replacement": "b"}],
                        }
                    )
                },
                recipient="canmore.update_textdoc",
            ),
            _cg_msg("a1", "u_miss", "assistant", "Done."),
        ],
    )
    (src_unk / "conversations.json").write_text(json.dumps([conv_unk]), encoding="utf-8")
    out_unk = tmp_path / "out_unk"
    assert main(["export", str(src_unk), "-o", str(out_unk)]) == 0
    err_unk = capsys.readouterr().err
    assert "Canvas update" in err_unk
    assert "unknown/unmatched document" in err_unk
    assert "no existing artifact note was marked incomplete" in err_unk
    note_unk = next((out_unk / "vault" / "conversations" / "chatgpt").glob("*.md")).read_text(
        encoding="utf-8"
    )
    assert "SAFE_BODY_V1" in note_unk
    assert "Incomplete Canvas artifact" not in note_unk
    drift_unk = json.loads((out_unk / "meta" / "drift_report.json").read_text(encoding="utf-8"))
    assert drift_unk["canvas_updates_skipped"] == 1
    assert drift_unk["warning_counts"]["canvas_update_unresolved_target"] == 1
    assert "unknown-target-doc" not in json.dumps(drift_unk)

    # Case 2: Truncated JSON update on existing doc -> preserves content, marks artifact incomplete
    src_trunc = tmp_path / "src_canvas_trunc"
    src_trunc.mkdir()
    conv_trunc = _cg_conv(
        "c-trunc",
        "Truncated Update Canvas",
        [
            _cg_msg("u1", "root", "user", "Create and update."),
            _cg_msg(
                "c1",
                "u1",
                "assistant",
                "",
                ct="code",
                extra_content={
                    "text": json.dumps({"name": "plan_doc", "content": "LAST_RECOVERABLE_V2"})
                },
                recipient="canmore.create_textdoc",
            ),
            _cg_msg(
                "u_bad",
                "c1",
                "assistant",
                "",
                ct="code",
                extra_content={"text": '{"name": "plan_doc", "updates": ['},
                recipient="canmore.update_textdoc",
            ),
            _cg_msg("a1", "u_bad", "assistant", "Done."),
        ],
    )
    (src_trunc / "conversations.json").write_text(json.dumps([conv_trunc]), encoding="utf-8")
    out_trunc = tmp_path / "out_trunc"
    assert main(["export", str(src_trunc), "-o", str(out_trunc)]) == 0
    err_trunc = capsys.readouterr().err
    assert "Canvas update" in err_trunc
    assert "1 affected artifact note(s) marked incomplete" in err_trunc
    note_trunc = next((out_trunc / "vault" / "conversations" / "chatgpt").glob("*.md")).read_text(
        encoding="utf-8"
    )
    assert "LAST_RECOVERABLE_V2" in note_trunc
    assert "Incomplete Canvas artifact" in note_trunc

    # Case 3: Both an incomplete artifact AND an unknown-target update -> stderr reports both
    src_both = tmp_path / "src_canvas_both"
    src_both.mkdir()
    conv_both = _cg_conv(
        "c-both",
        "Both Canvas Warnings",
        [
            _cg_msg("u1", "root", "user", "Create and update."),
            _cg_msg(
                "c1",
                "u1",
                "assistant",
                "",
                ct="code",
                extra_content={
                    "text": json.dumps({"name": "plan_doc", "content": "RECOVERABLE_BODY"})
                },
                recipient="canmore.create_textdoc",
            ),
            _cg_msg(
                "u_bad",
                "c1",
                "assistant",
                "",
                ct="code",
                extra_content={"text": '{"name": "plan_doc", "updates": ['},
                recipient="canmore.update_textdoc",
            ),
            _cg_msg(
                "u_miss",
                "u_bad",
                "assistant",
                "",
                ct="code",
                extra_content={
                    "text": json.dumps(
                        {
                            "name": "missing_doc",
                            "updates": [{"pattern": "a", "replacement": "b"}],
                        }
                    )
                },
                recipient="canmore.update_textdoc",
            ),
            _cg_msg("a1", "u_miss", "assistant", "Done."),
        ],
    )
    (src_both / "conversations.json").write_text(json.dumps([conv_both]), encoding="utf-8")
    out_both = tmp_path / "out_both"
    assert main(["export", str(src_both), "-o", str(out_both)]) == 0
    err_both = capsys.readouterr().err
    assert "Canvas update" in err_both
    assert "1 artifact note(s) marked incomplete" in err_both
    assert "1 update(s) targeted an unknown/unmatched document" in err_both
