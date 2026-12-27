"""Tests for destination ownership, interrupt/resume, and occupied-dir refusal."""

from __future__ import annotations

import json
import stat
import sys
from pathlib import Path

import pytest

from liberate.cli import main
from liberate.extractors.extract import conversations_from_vault
from liberate.vault_io import read_vault

SYN = Path(__file__).parent / "fixtures" / "synthetic"


def test_default_export_writes_local_vault_only_no_bundle(tmp_path):
    out_dir = tmp_path / "fresh"
    rc = main(["export", str(SYN / "claude"), "-o", str(out_dir)])
    assert rc == 0
    assert (out_dir / "vault").is_dir()
    assert not (out_dir / "penfield-bundle.zip").exists()
    job = json.loads((out_dir / "meta" / "job.json").read_text(encoding="utf-8"))
    assert job["status"] == "completed"


def test_refuses_completed_or_occupied_destination_without_modifying_files(tmp_path):
    # 1. Foreign occupied directory
    occupied = tmp_path / "user_files"
    occupied.mkdir()
    user_note = occupied / "notes.md"
    user_note.write_text("My private notes — do not touch.\n", encoding="utf-8")

    with pytest.raises(SystemExit, match="refusing occupied destination"):
        main(["export", str(SYN / "claude"), "-o", str(occupied)])
    assert user_note.read_text(encoding="utf-8") == "My private notes — do not touch.\n"
    assert not (occupied / "vault").exists()
    assert not (occupied / "meta").exists()

    # 2. Completed export cannot be repeat-imported or merged into
    done_dir = tmp_path / "done"
    assert main(["export", str(SYN / "claude"), "-o", str(done_dir)]) == 0
    before = {
        p.relative_to(done_dir).as_posix(): p.read_bytes()
        for p in sorted(done_dir.rglob("*"))
        if p.is_file()
    }
    with pytest.raises(SystemExit, match="refusing occupied destination"):
        main(["export", str(SYN / "chatgpt"), "-o", str(done_dir)])
    after = {
        p.relative_to(done_dir).as_posix(): p.read_bytes()
        for p in sorted(done_dir.rglob("*"))
        if p.is_file()
    }
    assert before == after


def test_resume_interrupted_same_job_preserves_edits_and_avoids_duplicates(tmp_path):
    out_dir = tmp_path / "interrupted"
    assert main(["export", str(SYN / "claude"), "-o", str(out_dir)]) == 0

    # Simulate an interruption: mark job.json back to in_progress, delete one conversation
    # note, and hand-edit another conversation note.
    job_path = out_dir / "meta" / "job.json"
    job = json.loads(job_path.read_text(encoding="utf-8"))
    job["status"] = "in_progress"
    job.pop("completed_at", None)
    job_path.write_text(json.dumps(job, indent=2) + "\n", encoding="utf-8")

    vault_dir = out_dir / "vault"
    conv_files = sorted((vault_dir / "conversations" / "claude").glob("*.md"))
    assert len(conv_files) >= 2
    deleted_path = conv_files[0]
    edited_path = conv_files[1]
    deleted_path.unlink()
    edited_path.write_text(
        edited_path.read_text(encoding="utf-8") + "\nHuman annotation preserved on resume.\n",
        encoding="utf-8",
    )

    # Resuming the exact same job recreates the missing note without duplicates or losing edits
    assert main(["export", str(SYN / "claude"), "-o", str(out_dir)]) == 0
    assert deleted_path.is_file()
    assert "Human annotation preserved on resume." in edited_path.read_text(encoding="utf-8")
    final_convs = sorted((vault_dir / "conversations" / "claude").glob("*.md"))
    assert len(final_convs) == len(conv_files)
    assert len({n.id for n in read_vault(vault_dir) if n.id}) == len(read_vault(vault_dir))
    assert json.loads(job_path.read_text(encoding="utf-8"))["status"] == "completed"


def test_refuses_resume_when_inputs_or_flags_changed(tmp_path):
    out_dir = tmp_path / "changed"
    assert main(["export", str(SYN / "claude"), "-o", str(out_dir)]) == 0
    job_path = out_dir / "meta" / "job.json"
    job = json.loads(job_path.read_text(encoding="utf-8"))
    job["status"] = "in_progress"
    job_path.write_text(json.dumps(job, indent=2) + "\n", encoding="utf-8")

    with pytest.raises(SystemExit, match="refusing occupied destination"):
        main(["export", str(SYN / "chatgpt"), "-o", str(out_dir)])
    with pytest.raises(SystemExit, match="refusing occupied destination"):
        main(["export", str(SYN / "claude"), "-o", str(out_dir), "--top", "1"])
    with pytest.raises(SystemExit, match="refusing occupied destination"):
        main(["export", str(SYN / "claude"), "-o", str(out_dir), "--include-branches"])


def test_exact_skill_resume_preserves_human_edits_and_guards_penfield_only_and_extract_out(
    tmp_path,
):
    # 1. Exact interrupted --skill resume preserves edits to SKILL.md, AGENTS.md, INDEX.md
    out_skill = tmp_path / "skill_resume"
    assert main(["export", str(SYN / "claude"), "-o", str(out_skill), "--skill"]) == 0
    (out_skill / "SKILL.md").write_text(
        (out_skill / "SKILL.md").read_text(encoding="utf-8") + "\n<!-- human skill edit -->\n",
        encoding="utf-8",
    )
    (out_skill / "AGENTS.md").write_text(
        (out_skill / "AGENTS.md").read_text(encoding="utf-8") + "\n# human agents note\n",
        encoding="utf-8",
    )
    (out_skill / "vault" / "INDEX.md").write_text(
        (out_skill / "vault" / "INDEX.md").read_text(encoding="utf-8") + "\nCustom index line\n",
        encoding="utf-8",
    )
    job_path = out_skill / "meta" / "job.json"
    job = json.loads(job_path.read_text(encoding="utf-8"))
    job["status"] = "in_progress"
    job_path.write_text(json.dumps(job, indent=2) + "\n", encoding="utf-8")

    assert main(["export", str(SYN / "claude"), "-o", str(out_skill), "--skill"]) == 0
    assert "human skill edit" in (out_skill / "SKILL.md").read_text(encoding="utf-8")
    assert "human agents note" in (out_skill / "AGENTS.md").read_text(encoding="utf-8")
    assert "Custom index line" in (out_skill / "vault" / "INDEX.md").read_text(encoding="utf-8")

    # 2. --only penfield refuses occupied destination without overwriting penfield-bundle.zip
    occ_pf = tmp_path / "occ_penfield"
    occ_pf.mkdir()
    existing_zip = occ_pf / "penfield-bundle.zip"
    existing_zip.write_bytes(b"KEEP_EXISTING_BUNDLE")
    with pytest.raises(SystemExit, match="refusing occupied destination"):
        main(["export", str(SYN / "claude"), "-o", str(occ_pf), "--only", "penfield"])
    assert existing_zip.read_bytes() == b"KEEP_EXISTING_BUNDLE"

    # 3. extract <vault> -o <occupied> refuses without overwriting existing files
    occ_ext = tmp_path / "occ_extract"
    (occ_ext / "meta").mkdir(parents=True)
    sentinel = occ_ext / "meta" / "merge_candidates.json"
    sentinel.write_text("KEEP_USER_META", encoding="utf-8")
    with pytest.raises(SystemExit, match="refusing occupied destination"):
        main(
            [
                "extract",
                str(out_skill / "vault"),
                "-o",
                str(occ_ext),
                "--llm-provider",
                "ollama",
                "--yes",
            ]
        )
    assert sentinel.read_text(encoding="utf-8") == "KEEP_USER_META"


def test_download_manifest_exits_with_browser_download_guidance_and_no_fetch_flag(tmp_path):
    manifest = tmp_path / "manifest-2026.json"
    manifest.write_text(
        json.dumps(
            {
                "version": "1.0",
                "data_files": [
                    {
                        "category": "conversations",
                        "filename": "conversations-000.zip",
                        "export_url": "https://claude.ai/export/0000/download/tok",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    for argv in (
        ["inspect", str(manifest)],
        ["export", str(manifest), "-o", str(tmp_path / "o1")],
        ["extract", str(manifest), "-o", str(tmp_path / "o2"), "--yes"],
        ["export", str(manifest), "--check-format"],
    ):
        with pytest.raises(SystemExit) as exc_info:
            main(argv)
        msg = str(exc_info.value)
        assert "cannot be fetched automatically" in msg
        assert "Save all ZIP files" in msg
        assert "point penfield-liberate at that folder" in msg

    # --fetch and --allow-insecure-http flags are removed
    for bad_flag in ("--fetch", "--allow-insecure-http"):
        with pytest.raises(SystemExit) as exc_info:
            main(["export", str(manifest), bad_flag])
        assert exc_info.value.code == 2


def test_unparseable_shard_fails_exit_and_keeps_job_resumable(tmp_path):
    src = tmp_path / "broken_shard"
    src.mkdir()
    (src / "conversations-000.json").write_text(
        json.dumps(
            [
                {
                    "id": "ok-1",
                    "title": "Good Chat",
                    "current_node": "m1",
                    "mapping": {
                        "m1": {
                            "id": "m1",
                            "parent": None,
                            "children": [],
                            "message": {
                                "author": {"role": "user"},
                                "content": {"content_type": "text", "parts": ["Hi"]},
                            },
                        }
                    },
                }
            ]
        ),
        encoding="utf-8",
    )
    (src / "conversations-001.json").write_text("{not valid json", encoding="utf-8")
    out = tmp_path / "out_broken"
    rc = main(["export", str(src), "-o", str(out)])
    assert rc == 1
    job = json.loads((out / "meta" / "job.json").read_text(encoding="utf-8"))
    assert job["status"] == "in_progress"


def test_export_to_penfield_api_refuses_occupied_destination(tmp_path):
    occ = tmp_path / "occupied_api"
    occ.mkdir()
    sentinel = occ / "notes.md"
    sentinel.write_text("USER_CONTENT", encoding="utf-8")
    with pytest.raises(SystemExit, match="refusing occupied destination"):
        main(["export", str(SYN / "claude"), "-o", str(occ), "--to", "penfield-api"])
    assert sentinel.read_text(encoding="utf-8") == "USER_CONTENT"


def test_cross_environment_resume_with_changed_dev_or_api_base_refused(tmp_path):
    from liberate.cli import _compute_input_fingerprint, build_subcommand_parser

    out_dir = tmp_path / "interrupted_dev"
    parser = build_subcommand_parser()
    args_dev = parser.parse_args(
        ["export", str(SYN / "claude"), "-o", str(out_dir), "--penfield", "--dev"]
    )
    args_prod = parser.parse_args(["export", str(SYN / "claude"), "-o", str(out_dir), "--penfield"])
    args_custom = parser.parse_args(
        [
            "export",
            str(SYN / "claude"),
            "-o",
            str(out_dir),
            "--penfield",
            "--api-base",
            "https://staging.example.com",
        ]
    )
    fp_dev = _compute_input_fingerprint(SYN / "claude", None, args_dev, extract_mode=False)
    fp_prod = _compute_input_fingerprint(SYN / "claude", None, args_prod, extract_mode=False)
    fp_custom = _compute_input_fingerprint(SYN / "claude", None, args_custom, extract_mode=False)
    assert fp_dev != fp_prod
    assert fp_dev != fp_custom
    assert fp_prod != fp_custom

    (out_dir / "meta").mkdir(parents=True)
    (out_dir / "meta" / "job.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "status": "in_progress",
                "mode": "export",
                "input_fingerprint": fp_dev,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="refusing occupied destination"):
        main(["export", str(SYN / "claude"), "-o", str(out_dir), "--penfield"])


def test_exact_interrupted_resume_preserves_obsidian_config_batches_progress_and_extract_reports(
    tmp_path, monkeypatch
):
    # 1. --init-obsidian + --skill exact interrupted resume preserves data.json, batch edits,
    #    and extra user annotations in staging/progress.json
    out_skill = tmp_path / "skill_resume"
    assert (
        main(
            [
                "export",
                str(SYN / "claude"),
                "-o",
                str(out_skill),
                "--skill",
                "--init-obsidian",
                "--min-messages",
                "1",
                "--min-signal",
                "-1.0",
            ]
        )
        == 0
    )
    obs_cfg = out_skill / "vault" / ".obsidian" / "plugins" / "wikilink-types" / "data.json"
    assert obs_cfg.exists()
    assert not (out_skill / "vault" / ".obsidian" / "plugins" / "obsidian-wikilink-types").exists()
    obs_cfg.write_text('{"custom_user_setting": true}\n', encoding="utf-8")
    batch1 = out_skill / "staging" / "batches" / "batch-001.md"
    batch1.write_text(batch1.read_text(encoding="utf-8") + "\n<!-- USER_BATCH_NOTE -->\n", "utf-8")
    prog_path = out_skill / "staging" / "progress.json"
    prog = json.loads(prog_path.read_text(encoding="utf-8"))
    prog["user_notes"] = "keep-top-level-annotation"
    if prog.get("batches"):
        prog["batches"][0]["user_batch_note"] = "keep-batch-annotation"
    prog_path.write_text(json.dumps(prog, indent=2), encoding="utf-8")

    # Simulate interrupted job
    job_path = out_skill / "meta" / "job.json"
    job = json.loads(job_path.read_text(encoding="utf-8"))
    job["status"] = "in_progress"
    job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")

    assert (
        main(
            [
                "export",
                str(SYN / "claude"),
                "-o",
                str(out_skill),
                "--skill",
                "--init-obsidian",
                "--min-messages",
                "1",
                "--min-signal",
                "-1.0",
            ]
        )
        == 0
    )
    assert '"custom_user_setting": true' in obs_cfg.read_text(encoding="utf-8")
    assert "USER_BATCH_NOTE" in batch1.read_text(encoding="utf-8")
    prog_after = json.loads(prog_path.read_text(encoding="utf-8"))
    assert prog_after.get("user_notes") == "keep-top-level-annotation"
    if prog_after.get("batches"):
        assert prog_after["batches"][0].get("user_batch_note") == "keep-batch-annotation"

    # Also verify pre-existing batch-001.md is preserved if progress.json was not written yet
    prog_path.unlink()
    job["status"] = "in_progress"
    job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")
    assert (
        main(
            [
                "export",
                str(SYN / "claude"),
                "-o",
                str(out_skill),
                "--skill",
                "--init-obsidian",
                "--min-messages",
                "1",
                "--min-signal",
                "-1.0",
            ]
        )
        == 0
    )
    assert "USER_BATCH_NOTE" in batch1.read_text(encoding="utf-8")

    # 2. Interrupted extract resume preserves user-edited INDEX.md and GRAPH_REPORT.md
    from liberate.extractors import llm as llm_mod

    class _DummyProvider(llm_mod.LLMProvider):
        name = "ollama"
        default_model = "dummy"

        def extract(self, system_prompt: str, content: str) -> str:
            return json.dumps(
                {
                    "decisions": [
                        {
                            "content": "Decided to use PostgreSQL for ACID durability in billing.",
                            "importance": 0.8,
                            "confidence": 0.9,
                            "tags": ["postgres", "billing"],
                        }
                    ],
                    "entities": [],
                    "relationships": [],
                }
            )

    monkeypatch.setattr(llm_mod, "get_provider", lambda *_a, **_k: _DummyProvider())

    out_ext = tmp_path / "extract_resume"
    assert (
        main(
            [
                "extract",
                str(SYN / "claude"),
                "-o",
                str(out_ext),
                "--llm-provider",
                "ollama",
                "--min-messages",
                "1",
                "--min-signal",
                "-1.0",
                "--no-pass2",
                "--yes",
            ]
        )
        == 0
    )
    idx_p = out_ext / "vault" / "INDEX.md"
    grp_p = out_ext / "vault" / "GRAPH_REPORT.md"
    idx_p.write_text(idx_p.read_text(encoding="utf-8") + "\n<!-- USER_INDEX_EDIT -->\n", "utf-8")
    grp_p.write_text(grp_p.read_text(encoding="utf-8") + "\n<!-- USER_GRAPH_EDIT -->\n", "utf-8")

    ext_job_path = out_ext / "meta" / "job.json"
    ext_job = json.loads(ext_job_path.read_text(encoding="utf-8"))
    ext_job["status"] = "in_progress"
    ext_job_path.write_text(json.dumps(ext_job, indent=2), encoding="utf-8")

    assert (
        main(
            [
                "extract",
                str(SYN / "claude"),
                "-o",
                str(out_ext),
                "--llm-provider",
                "ollama",
                "--min-messages",
                "1",
                "--min-signal",
                "-1.0",
                "--no-pass2",
                "--yes",
            ]
        )
        == 0
    )
    assert "USER_INDEX_EDIT" in idx_p.read_text(encoding="utf-8")
    assert "USER_GRAPH_EDIT" in grp_p.read_text(encoding="utf-8")


def test_unknown_paid_model_displays_unavailable_cost_never_another_models_price(tmp_path, capsys):
    rc = main(
        [
            "extract",
            str(SYN / "claude"),
            "-o",
            str(tmp_path / "est_out"),
            "--llm-provider",
            "openrouter",
            "--llm-model",
            "anthropic/claude-opus-unknown",
            "--min-messages",
            "1",
            "--min-signal",
            "-1.0",
            "--estimate-only",
        ]
    )
    assert rc == 0
    err = capsys.readouterr().err
    assert "est. cost: unavailable for anthropic/claude-opus-unknown" in err
    assert "<$0.01" not in err and "~$" not in err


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


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="POSIX 0700 directory permissions are not enforced by Windows NTFS ACLs",
)
def test_output_directories_created_with_0700_permissions(tmp_path):
    src = tmp_path / "cg_perms"
    src.mkdir()
    conv = _cg_conv("c1", "Private Chat Title", [_cg_msg("u1", "root", "user", "hello")])
    (src / "conversations-000.json").write_text(json.dumps([conv]), encoding="utf-8")

    out = tmp_path / "private_out"
    assert main(["export", str(src), "-o", str(out)]) == 0

    for d in (
        out,
        out / "meta",
        out / "vault",
        out / "vault" / "conversations",
        out / "vault" / "conversations" / "chatgpt",
    ):
        assert d.is_dir()
        assert stat.S_IMODE(d.stat().st_mode) == 0o700, f"{d} had mode {oct(d.stat().st_mode)}"


def test_symlinked_output_parent_works_and_inner_symlink_fails_cleanly(tmp_path):
    src = tmp_path / "cg_sym"
    src.mkdir()
    conv = _cg_conv("c1", "Symlink Test", [_cg_msg("u1", "root", "user", "hello")])
    (src / "conversations-000.json").write_text(json.dumps([conv]), encoding="utf-8")

    # 1. Symlinked parent dir (like macOS /tmp -> /private/tmp) MUST succeed
    real_parent = tmp_path / "real_parent"
    real_parent.mkdir()
    link_parent = tmp_path / "link_parent"
    try:
        link_parent.symlink_to(real_parent, target_is_directory=True)
    except OSError as exc:
        if sys.platform == "win32":
            pytest.skip(f"Windows symlink privilege unavailable: {exc}")
        raise
    out_under_link = link_parent / "liberated_out"
    assert main(["export", str(src), "-o", str(out_under_link)]) == 0
    assert (real_parent / "liberated_out" / "vault").is_dir()

    # 2. Symlink planted INSIDE output dir MUST fail with clean SystemExit("error: ...")
    out_bad = tmp_path / "bad_inner"
    assert main(["export", str(src), "-o", str(out_bad)]) == 0
    outside = tmp_path / "outside_target"
    outside.mkdir()
    import shutil

    # Mark the job in_progress so re-running resumes into out_bad and hits the planted symlink
    job_file = out_bad / "meta" / "job.json"
    job_data = json.loads(job_file.read_text(encoding="utf-8"))
    job_data["status"] = "in_progress"
    job_file.write_text(json.dumps(job_data), encoding="utf-8")
    shutil.rmtree(out_bad / "vault")
    (out_bad / "vault").symlink_to(outside, target_is_directory=True)
    with pytest.raises(SystemExit) as exc:
        main(["export", str(src), "-o", str(out_bad)])
    msg = str(exc.value)
    assert msg.startswith("error:")
    assert "symlink" in msg.lower()


def test_extract_vault_separate_output_preserves_source_and_resumes_after_budget_cap(
    tmp_path, monkeypatch
):
    from liberate.extractors import llm as llm_mod

    syn_claude = Path(__file__).parent / "fixtures" / "synthetic" / "claude"
    src_out = tmp_path / "source_export"
    assert main(["export", str(syn_claude), "-o", str(src_out)]) == 0
    src_vault = src_out / "vault"

    # Snapshot every file in source_export/vault to prove zero mutation!
    def _snap(root: Path) -> dict[str, bytes]:
        return {
            p.relative_to(root).as_posix(): p.read_bytes()
            for p in sorted(root.rglob("*"))
            if p.is_file()
        }

    before_src = _snap(src_vault)

    calls: list[str] = []

    class _CountingProvider(llm_mod.LLMProvider):
        name = "openai"
        default_model = "gpt-4o-mini"

        def validate_credentials(self) -> None:
            return None

        def extract(self, system_prompt: str, content: str) -> str:
            if self.budget is not None:
                res = self.budget.reserve(system_prompt, content)
            else:
                res = None
            calls.append(content[:80])
            idx = len(calls)
            resp_txt = json.dumps(
                {
                    "decisions": [
                        {
                            "content": (
                                f"Architectural decision #{idx}: keep source vault immutable "
                                f"and write distilled notes cleanly to target vault."
                            ),
                            "importance": 0.8,
                            "confidence": 0.9,
                            "tags": ["architecture", "vault"],
                        }
                    ],
                    "entities": [],
                    "relationships": [],
                }
            )
            if self.budget is not None and res is not None:
                self.budget.settle(
                    res, actual_input_tokens=100, actual_output_tokens=80, response_text=resp_txt
                )
            return resp_txt

    monkeypatch.setattr(llm_mod, "get_provider", lambda *_a, **_k: _CountingProvider())

    dest_out = tmp_path / "distilled_out"
    # Run 1: cap at 1 call -> hits budget cap, exits 1, leaves job in_progress, does NOT touch src
    rc1 = main(
        [
            "extract",
            str(src_vault),
            "-o",
            str(dest_out),
            "--llm-provider",
            "openai",
            "--min-messages",
            "1",
            "--min-signal",
            "-1.0",
            "--max-calls",
            "1",
            "--no-pass2",
            "--concurrency",
            "1",
            "--yes",
        ]
    )
    assert rc1 == 1
    assert len(calls) == 1
    assert _snap(src_vault) == before_src  # Source vault untouched!
    job1 = json.loads((dest_out / "meta" / "job.json").read_text(encoding="utf-8"))
    assert job1["status"] == "in_progress"
    assert job1["mode"] == "extract_vault"
    assert (dest_out / "vault").is_dir()

    # Run 2: raise --max-calls and re-run exact same command -> resumes cleanly from cache!
    rc2 = main(
        [
            "extract",
            str(src_vault),
            "-o",
            str(dest_out),
            "--llm-provider",
            "openai",
            "--min-messages",
            "1",
            "--min-signal",
            "-1.0",
            "--max-calls",
            "10",
            "--no-pass2",
            "--concurrency",
            "1",
            "--yes",
        ]
    )
    assert rc2 == 0
    assert len(calls) == len(conversations_from_vault(src_vault))  # Run 1 call reused from cache
    assert _snap(src_vault) == before_src  # Source vault STILL untouched!
    job2 = json.loads((dest_out / "meta" / "job.json").read_text(encoding="utf-8"))
    assert job2["status"] == "completed"
    # Standalone target vault has Tier-0 gold notes + distilled memories and passes verify & bundle!
    dest_notes = read_vault(dest_out / "vault")
    assert any(n.note_type == "decision" for n in dest_notes)
    assert any(n.note_type in ("native_memory", "project", "project_doc") for n in dest_notes)
    assert main(["verify", str(dest_out / "vault")]) == 0
    assert main(["bundle", str(dest_out / "vault"), "-o", str(dest_out / "standalone.zip")]) == 0
    assert (dest_out / "standalone.zip").is_file()

    # Run 3: completed destination refuses repeat extract without modifying files
    with pytest.raises(SystemExit, match="refusing occupied destination"):
        main(
            [
                "extract",
                str(src_vault),
                "-o",
                str(dest_out),
                "--llm-provider",
                "openai",
                "--min-messages",
                "1",
                "--min-signal",
                "-1.0",
                "--max-calls",
                "10",
                "--no-pass2",
                "--yes",
            ]
        )

    # Also verify --allow-partial resumes an interrupted extract_vault and marks completed_partial
    partial_out = tmp_path / "partial_out"
    calls.clear()
    assert (
        main(
            [
                "extract",
                str(src_vault),
                "-o",
                str(partial_out),
                "--llm-provider",
                "openai",
                "--min-messages",
                "1",
                "--min-signal",
                "-1.0",
                "--max-calls",
                "1",
                "--no-pass2",
                "--concurrency",
                "1",
                "--yes",
            ]
        )
        == 1
    )
    assert (
        main(
            [
                "extract",
                str(src_vault),
                "-o",
                str(partial_out),
                "--llm-provider",
                "openai",
                "--min-messages",
                "1",
                "--min-signal",
                "-1.0",
                "--max-calls",
                "1",
                "--allow-partial",
                "--no-pass2",
                "--concurrency",
                "1",
                "--yes",
            ]
        )
        == 0
    )
    pjob = json.loads((partial_out / "meta" / "job.json").read_text(encoding="utf-8"))
    assert pjob["status"] == "completed_partial"
    assert _snap(src_vault) == before_src
