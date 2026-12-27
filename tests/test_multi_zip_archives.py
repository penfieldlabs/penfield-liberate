"""Tests for multi-ZIP component folders and multi-ZIP outer archives."""

from __future__ import annotations

import json
import os
import sys
import zipfile
from pathlib import Path
from unittest import mock

import pytest

from liberate import archive as archive_mod
from liberate.archive import Archive, FileTooLargeError, catalog_archive_media, materialize_export
from liberate.cli import _is_vault_input, main
from liberate.parsers.claude import ClaudeParser
from liberate.vault_io import read_vault


def _write_zip(path: Path, entries: dict[str, str | bytes]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in entries.items():
            zf.writestr(name, content.encode("utf-8") if isinstance(content, str) else content)
    return path


def _component_payloads() -> tuple[dict[str, str], dict[str, str], dict[str, str], str, str]:
    conv_json = json.dumps(
        [
            {
                "uuid": "conv-arch-1",
                "name": "Database Architecture",
                "created_at": "2026-06-01T10:00:00Z",
                "updated_at": "2026-06-01T10:05:00Z",
                "project_uuid": "proj-core-1",
                "chat_messages": [
                    {
                        "uuid": "m1",
                        "sender": "human",
                        "text": "Should we use Postgres or SQLite for the ledger?",
                        "created_at": "2026-06-01T10:00:00Z",
                    },
                    {
                        "uuid": "m2",
                        "sender": "assistant",
                        "text": "Postgres gives transactional durability and concurrent writes.",
                        "created_at": "2026-06-01T10:02:00Z",
                    },
                ],
            }
        ]
    )
    proj_json = json.dumps(
        {
            "uuid": "proj-core-1",
            "name": "Core Ledger",
            "description": "Ledger architecture project.",
            "prompt_template": "Prioritize ACID guarantees.",
            "created_at": "2026-05-20T09:00:00Z",
            "docs": [
                {
                    "uuid": "doc-1",
                    "filename": "design.md",
                    "content": "Ledger invariants and schema rules.",
                    "created_at": "2026-05-21T09:00:00Z",
                }
            ],
        }
    )
    cloud_json = json.dumps(
        {
            "claude_code_cloud": [
                {
                    "session_id": "sess-cloud-001",
                    "created_at": "2026-06-02T12:00:00Z",
                    "role": "user",
                    "content": [{"type": "text", "text": "Run the ledger migration checks."}],
                },
                {
                    "session_id": "sess-cloud-001",
                    "created_at": "2026-06-02T12:01:00Z",
                    "role": "assistant",
                    "content": [{"type": "text", "text": "All migration checks passed cleanly."}],
                },
            ]
        }
    )
    memories_json = json.dumps([{"conversations_memory": "Prefers PostgreSQL for billing."}])
    download_manifest = json.dumps(
        {
            "version": "1.0",
            "data_files": [
                {
                    "category": "conversations",
                    "filename": "conversations-000.zip",
                    "export_url": "https://claude.ai/export/00000000-0000-0000-0000-000000000001/download/tok1",
                },
                {
                    "category": "projects",
                    "filename": "projects-000.zip",
                    "export_url": "https://claude.ai/export/00000000-0000-0000-0000-000000000001/download/tok2",
                },
            ],
        }
    )
    return (
        {"conversations.json": conv_json},
        {"projects/proj-core-1.json": proj_json},
        {"claude_code_cloud/channel_session_transcripts.json": cloud_json},
        memories_json,
        download_manifest,
    )


def _vault_signature(vault_dir: Path) -> list[tuple[str, str, str, dict[str, list[str]]]]:
    notes = read_vault(vault_dir)
    sig = []
    for n in sorted(notes, key=lambda x: x.rel_path):
        if n.is_meta_note:
            continue
        sig.append(
            (
                n.rel_path,
                n.note_type,
                n.memory_type,
                {k: sorted(v) for k, v in sorted(n.relationships.items())},
            )
        )
    return sig


def test_folder_of_component_zips_and_outer_zip_match_extracted_dir(tmp_path, capsys):
    conv_e, proj_e, cloud_e, mem_json, dl_manifest = _component_payloads()

    # Shape A: already-extracted directory
    extracted = tmp_path / "extracted_dir"
    (extracted / "projects").mkdir(parents=True)
    (extracted / "claude_code_cloud").mkdir(parents=True)
    (extracted / "conversations.json").write_text(conv_e["conversations.json"], encoding="utf-8")
    (extracted / "projects" / "proj-core-1.json").write_text(
        proj_e["projects/proj-core-1.json"], encoding="utf-8"
    )
    (extracted / "claude_code_cloud" / "channel_session_transcripts.json").write_text(
        cloud_e["claude_code_cloud/channel_session_transcripts.json"], encoding="utf-8"
    )
    (extracted / "memories.json").write_text(mem_json, encoding="utf-8")

    # Shape B: folder of downloaded component .zip files + loose memories.json + manifest-*.json
    #          + an unrelated README.md (must never be mistaken for an existing Markdown vault!)
    zip_folder = tmp_path / "downloaded_folder"
    zip_folder.mkdir()
    _write_zip(zip_folder / "conversations-000.zip", conv_e)
    _write_zip(zip_folder / "projects-000.zip", proj_e)
    _write_zip(zip_folder / "components" / "claude_code_cloud-000.zip", cloud_e)
    (zip_folder / "memories.json").write_text(mem_json, encoding="utf-8")
    (zip_folder / "manifest-2026-06.json").write_text(dl_manifest, encoding="utf-8")
    (zip_folder / "README.md").write_text("Download notes.\n", encoding="utf-8")

    assert _is_vault_input(zip_folder) is False

    # Shape C: outer .zip containing multiple component .zip files + loose memories.json + manifest
    outer_zip = tmp_path / "anthropic-bundle.zip"
    with zipfile.ZipFile(outer_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(zip_folder / "conversations-000.zip", "conversations-000.zip")
        zf.write(zip_folder / "projects-000.zip", "projects-000.zip")
        zf.write(
            zip_folder / "components" / "claude_code_cloud-000.zip",
            "claude_code_cloud-000.zip",
        )
        zf.writestr("memories.json", mem_json)
        zf.writestr("manifest-2026-06.json", dl_manifest)

    inspect_summaries = {}
    vault_sigs = {}
    for label, src in (
        ("extracted", extracted),
        ("folder_of_zips", zip_folder),
        ("outer_zip", outer_zip),
    ):
        capsys.readouterr()
        assert main(["inspect", str(src), "--json"]) == 0
        ins = json.loads(capsys.readouterr().out)
        inspect_summaries[label] = {
            "source": ins["source"],
            "total_items": ins["total_items"],
            "by_kind": ins["by_kind"],
            "archived_total": ins["archived_total"],
        }

        out_dir = tmp_path / f"out_{label}"
        assert main(["export", str(src), "-o", str(out_dir)]) == 0
        assert main(["verify", str(out_dir / "vault")]) == 0
        # Download manifest beside component zips must not leak into drift_report
        assert not (out_dir / "meta" / "drift_report.json").exists()
        vault_sigs[label] = _vault_signature(out_dir / "vault")

    assert inspect_summaries["folder_of_zips"] == inspect_summaries["extracted"]
    assert inspect_summaries["outer_zip"] == inspect_summaries["extracted"]
    assert inspect_summaries["extracted"]["source"] == "claude"
    assert inspect_summaries["extracted"]["total_items"] == 5

    assert vault_sigs["folder_of_zips"] == vault_sigs["extracted"]
    assert vault_sigs["outer_zip"] == vault_sigs["extracted"]
    # Verify conversations, project, project_doc, claude_code_cloud, native_memory + part_of links
    note_types = [nt for _, nt, _, _ in vault_sigs["extracted"]]
    assert note_types.count("conversation") == 2
    assert note_types.count("project") == 1
    assert note_types.count("project_doc") == 1
    assert note_types.count("native_memory") == 1
    assert any("part_of" in rels for _, _, _, rels in vault_sigs["extracted"])


def test_materialize_export_unpacks_once_with_private_permissions_and_cleans_up(tmp_path):
    conv_e, proj_e, _, _, _ = _component_payloads()
    folder = tmp_path / "multi_folder"
    _write_zip(folder / "conversations-000.zip", conv_e)
    _write_zip(folder / "projects-000.zip", proj_e)

    seen_local: Path | None = None
    with materialize_export(folder) as local_path:
        seen_local = local_path
        assert local_path != folder
        assert local_path.is_dir()
        if os.name == "posix":
            assert (local_path.stat().st_mode & 0o777) == 0o700
        # Opening Archive on local_path directly reuses the already-merged directory
        with Archive(local_path) as ar:
            assert ar.local_path == local_path.resolve()
            assert ar.find("conversations.json")
            assert ar.find_under_dir("projects", "*.json")

    assert seen_local is not None
    assert not seen_local.exists()


def test_multi_zip_safety_guards_symlink_budgets_and_depth_cap(tmp_path, monkeypatch):
    conv_e, proj_e, _, _, _ = _component_payloads()

    # 1. Symlinked .zip inside a directory is refused
    outside_zip = _write_zip(tmp_path / "outside.zip", conv_e)
    sym_dir = tmp_path / "folder_with_symlink_zip"
    sym_dir.mkdir()
    try:
        (sym_dir / "conversations-000.zip").symlink_to(outside_zip)
    except OSError:
        if sys.platform != "win32":
            raise
    else:
        with pytest.raises(ValueError, match="symlink"):
            with Archive(sym_dir):
                pass
        with pytest.raises(ValueError, match="symlink"):
            with materialize_export(sym_dir):
                pass

    # 2. Aggregate byte budget enforced across multiple component .zip files (folder & outer zip)
    big_folder = tmp_path / "budget_folder"
    _write_zip(big_folder / "a.zip", {"a.json": "x" * 2048})
    _write_zip(big_folder / "b.zip", {"b.json": "y" * 2048})
    with pytest.raises(ValueError, match="byte budget"):
        with Archive(big_folder, max_unpack_bytes=3000):
            pass

    big_outer = tmp_path / "budget_outer.zip"
    with zipfile.ZipFile(big_outer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(big_folder / "a.zip", "a.zip")
        zf.write(big_folder / "b.zip", "b.zip")
    with pytest.raises(ValueError, match="byte budget"):
        with Archive(big_outer, max_unpack_bytes=3000):
            pass

    # 3. Aggregate member budget enforced across multiple component .zip files (folder & outer zip)
    mem_folder = tmp_path / "member_folder"
    _write_zip(mem_folder / "m1.zip", {"f1.json": "{}", "f2.json": "{}"})
    _write_zip(mem_folder / "m2.zip", {"f3.json": "{}", "f4.json": "{}"})
    mem_outer = tmp_path / "member_outer.zip"
    with zipfile.ZipFile(mem_outer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(mem_folder / "m1.zip", "m1.zip")
        zf.write(mem_folder / "m2.zip", "m2.zip")

    monkeypatch.setattr(archive_mod, "DEFAULT_MAX_UNPACK_MEMBERS", 3)
    with pytest.raises(ValueError, match="member limit"):
        with Archive(mem_folder):
            pass
    with pytest.raises(ValueError, match="member limit"):
        with Archive(mem_outer):
            pass
    monkeypatch.undo()

    # 4. Max nesting depth = 1 enforced (no recursive zip-of-zip-of-zip unpacking),
    #    both on direct Archive() AND through materialize_export() -> Archive(local_path)!
    deep_inner = _write_zip(tmp_path / "deep_inner.zip", conv_e)
    mid_zip = tmp_path / "mid.zip"
    with zipfile.ZipFile(mid_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(deep_inner, "deep_inner.zip")

    depth_folder = tmp_path / "depth_folder"
    depth_folder.mkdir()
    (depth_folder / "mid.zip").write_bytes(mid_zip.read_bytes())
    _write_zip(depth_folder / "projects-000.zip", proj_e)

    with materialize_export(depth_folder) as local_dir:
        with Archive(local_dir) as ar:
            assert ar.find("conversations.json") == []
            assert ar.find("deep_inner.zip")
            assert ar.find_under_dir("projects", "*.json")

    depth_outer = tmp_path / "depth_outer.zip"
    with zipfile.ZipFile(depth_outer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(mid_zip, "mid.zip")
        zf.write(depth_folder / "projects-000.zip", "projects-000.zip")

    with materialize_export(depth_outer) as local_outer:
        with Archive(local_outer) as ar:
            assert ar.find("conversations.json") == []
            assert ar.find("deep_inner.zip")
            assert ar.find_under_dir("projects", "*.json")


def test_archive_module_has_zero_network_imports_and_refuses_manifest_directly(tmp_path):
    import ast

    tree = ast.parse(Path(archive_mod.__file__).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".", 1)[0])
    assert imported.isdisjoint({"urllib", "http", "socket", "ssl", "httpx", "requests"})

    manifest = tmp_path / "manifest-abc.json"
    manifest.write_text(
        json.dumps({"data_files": [{"export_url": "https://claude.ai/export/1/download/t"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="cannot be fetched automatically"):
        with Archive(manifest):
            pass
    with pytest.raises(ValueError, match="Save all ZIP files"):
        with materialize_export(manifest):
            pass


def test_loose_project_json_with_url_is_not_misclassified_as_manifest(tmp_path):
    conv_e, _, _, _, _ = _component_payloads()
    proj_with_url = json.dumps(
        {
            "uuid": "proj-url-1",
            "name": "Website Redesign",
            "description": "Tracking redesign milestones and live previews.",
            "url": "https://example.com/projects/website-redesign",
            "created_at": "2026-06-01T00:00:00Z",
        }
    )

    # Standalone file must NOT be classified as a download manifest
    proj_file = tmp_path / "proj-url-1.json"
    proj_file.write_text(proj_with_url, encoding="utf-8")
    assert archive_mod.is_download_manifest(proj_file) is False

    # Identical 2-note vault across extracted dir, folder-of-ZIPs, and outer-ZIP
    extracted = tmp_path / "ext_url"
    (extracted / "projects").mkdir(parents=True)
    (extracted / "conversations.json").write_text(conv_e["conversations.json"], encoding="utf-8")
    (extracted / "projects" / "proj-url-1.json").write_text(proj_with_url, encoding="utf-8")

    folder = tmp_path / "folder_url"
    _write_zip(folder / "conversations-000.zip", conv_e)
    (folder / "projects").mkdir(parents=True)
    (folder / "projects" / "proj-url-1.json").write_text(proj_with_url, encoding="utf-8")

    outer = tmp_path / "outer_url.zip"
    with zipfile.ZipFile(outer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(folder / "conversations-000.zip", "conversations-000.zip")
        zf.writestr("projects/proj-url-1.json", proj_with_url)

    sigs = {}
    for label, src in (("ext", extracted), ("folder", folder), ("outer", outer)):
        out = tmp_path / f"out_{label}"
        assert main(["export", str(src), "-o", str(out)]) == 0
        assert main(["verify", str(out / "vault")]) == 0
        sigs[label] = _vault_signature(out / "vault")

    assert len(sigs["ext"]) == 2
    assert sigs["folder"] == sigs["ext"]
    assert sigs["outer"] == sigs["ext"]


def test_mixed_outer_zip_unpacks_component_zip_while_flat_export_ignores_zip_attachments(tmp_path):
    conv_e, proj_e, _, _, _ = _component_payloads()

    # 1. Mixed loose conversations.json + projects-000.zip produces identical 3-note vault
    #    in BOTH folder and outer ZIP!
    mixed_folder = tmp_path / "mixed_folder"
    mixed_folder.mkdir()
    (mixed_folder / "conversations.json").write_text(conv_e["conversations.json"], encoding="utf-8")
    _write_zip(mixed_folder / "projects-000.zip", proj_e)

    mixed_outer = tmp_path / "mixed_outer.zip"
    with zipfile.ZipFile(mixed_outer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("conversations.json", conv_e["conversations.json"])
        zf.write(mixed_folder / "projects-000.zip", "projects-000.zip")

    out_mf = tmp_path / "out_mf"
    out_mo = tmp_path / "out_mo"
    assert main(["export", str(mixed_folder), "-o", str(out_mf)]) == 0
    assert main(["export", str(mixed_outer), "-o", str(out_mo)]) == 0
    sig_mf = _vault_signature(out_mf / "vault")
    sig_mo = _vault_signature(out_mo / "vault")
    assert len(sig_mf) == 3
    assert sig_mo == sig_mf

    # 2. Ordinary flat export (ZIP or folder) with 2 user ZIP attachments MUST NOT unpack them!
    att_zip_1 = _write_zip(tmp_path / "file-att-1.zip", proj_e)
    att_zip_2 = _write_zip(tmp_path / "file-att-2.zip", {"notes.txt": "attachment"})

    flat_zip = tmp_path / "flat_with_two_att_zips.zip"
    with zipfile.ZipFile(flat_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("conversations.json", conv_e["conversations.json"])
        zf.write(att_zip_1, "file-att-1.zip")
        zf.write(att_zip_2, "file-att-2.zip")

    flat_dir = tmp_path / "flat_dir_with_two_att_zips"
    flat_dir.mkdir()
    (flat_dir / "conversations.json").write_text(conv_e["conversations.json"], encoding="utf-8")
    (flat_dir / "file-att-1.zip").write_bytes(att_zip_1.read_bytes())
    (flat_dir / "file-att-2.zip").write_bytes(att_zip_2.read_bytes())

    for label, src in (("flat_zip", flat_zip), ("flat_dir", flat_dir)):
        out = tmp_path / f"out_{label}"
        assert main(["export", str(src), "-o", str(out)]) == 0
        sig = _vault_signature(out / "vault")
        # Only the 1 conversation note — zero project/project_doc notes leaked from attachments!
        assert [nt for _, nt, _, _ in sig] == ["conversation"]


def test_duplicate_outer_component_zip_names_preserve_both_and_flat_duplicates_rejected(tmp_path):
    c1 = json.dumps(
        [
            {
                "uuid": "dup-conv-first",
                "name": "First Distinct Chat",
                "created_at": "2026-06-01T10:00:00Z",
                "chat_messages": [
                    {"uuid": "m1", "sender": "human", "text": "First body"},
                    {"uuid": "m2", "sender": "assistant", "text": "First reply"},
                ],
            }
        ]
    )
    c2 = json.dumps(
        [
            {
                "uuid": "dup-conv-second",
                "name": "Second Distinct Chat",
                "created_at": "2026-06-02T10:00:00Z",
                "chat_messages": [
                    {"uuid": "m3", "sender": "human", "text": "Second body"},
                    {"uuid": "m4", "sender": "assistant", "text": "Second reply"},
                ],
            }
        ]
    )
    z1 = _write_zip(tmp_path / "first.zip", {"conversations.json": c1})
    z2 = _write_zip(tmp_path / "second.zip", {"conversations.json": c2})

    # Outer ZIP contains TWO distinct entries with identical member name "conversations-000.zip"
    outer_dup = tmp_path / "outer_dup_names.zip"
    with zipfile.ZipFile(outer_dup, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(z1, "conversations-000.zip")
        zf.write(z2, "conversations-000.zip")

    out_dir = tmp_path / "out_dup"
    assert main(["export", str(outer_dup), "-o", str(out_dir)]) == 0
    assert main(["verify", str(out_dir / "vault")]) == 0
    conv_ids = {n.id for n in read_vault(out_dir / "vault") if n.note_type == "conversation"}
    assert conv_ids == {"dup-conv-first", "dup-conv-second"}

    # Flat ZIP with duplicate member name is explicitly rejected (no silent substitution)
    flat_dup = tmp_path / "flat_dup.zip"
    with zipfile.ZipFile(flat_dup, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("conversations.json", c1)
        zf.writestr("conversations.json", c2)
    with pytest.raises(ValueError, match="Duplicate archive member name"):
        with Archive(flat_dup):
            pass


def test_outer_zip_enforces_single_unified_byte_and_member_budget(tmp_path, monkeypatch):
    # Inner zip expands to 400 bytes; staged zip itself is ~200+ bytes -> combined > 450 bytes!
    inner = _write_zip(tmp_path / "inner_u.zip", {"a.json": "a" * 200, "b.json": "b" * 200})
    staged_size = inner.stat().st_size
    assert staged_size > 100
    outer = tmp_path / "outer_u.zip"
    with zipfile.ZipFile(outer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(inner, "conversations-000.zip")
        zf.writestr("extra.json", "{}")

    # Combined staged_size + 400 expanded exceeds limit of staged_size + 300!
    with pytest.raises(ValueError, match="byte budget"):
        with Archive(outer, max_unpack_bytes=staged_size + 300):
            pass

    # Combined outer zip entry (1) + 2 inner entries (2) + loose extra (1) = 4 > limit 3!
    monkeypatch.setattr(archive_mod, "DEFAULT_MAX_UNPACK_MEMBERS", 3)
    with pytest.raises(ValueError, match="member limit"):
        with Archive(outer):
            pass


def test_keyboard_interrupt_cleans_up_temp_dirs_in_folder_and_outer_zip(tmp_path, monkeypatch):
    conv_e, proj_e, _, _, _ = _component_payloads()
    folder = tmp_path / "kb_folder"
    _write_zip(folder / "conversations-000.zip", conv_e)
    _write_zip(folder / "projects-000.zip", proj_e)
    outer = tmp_path / "kb_outer.zip"
    with zipfile.ZipFile(outer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(folder / "conversations-000.zip", "conversations-000.zip")
        zf.write(folder / "projects-000.zip", "projects-000.zip")

    scratch_tmp = tmp_path / "isolated_tmp"
    scratch_tmp.mkdir()
    monkeypatch.setenv("TMPDIR", str(scratch_tmp))
    monkeypatch.setattr(archive_mod.tempfile, "tempdir", str(scratch_tmp))

    orig_unpack = archive_mod._safe_unpack_zip
    call_count = [0]

    def _interrupt_on_second(*args, **kwargs):
        call_count[0] += 1
        if call_count[0] == 2:
            raise KeyboardInterrupt("simulated user cancel")
        return orig_unpack(*args, **kwargs)

    monkeypatch.setattr(archive_mod, "_safe_unpack_zip", _interrupt_on_second)

    for src in (folder, outer):
        call_count[0] = 0
        with pytest.raises(KeyboardInterrupt):
            with Archive(src):
                pass
        assert list(scratch_tmp.iterdir()) == [], f"Leaked temp dir for {src.name}!"


def test_colocated_manifest_ignored_consistently_in_flat_and_single_nested_zips(tmp_path):
    conv_e, _, _, _, dl_manifest = _component_payloads()

    # 1. Flat ZIP containing conversations.json + manifest-2026.json
    flat_zip = _write_zip(
        tmp_path / "flat_with_manifest.zip",
        {
            "conversations.json": conv_e["conversations.json"],
            "manifest-2026.json": dl_manifest,
        },
    )
    with Archive(flat_zip) as ar:
        assert ar.find("manifest-2026.json") == []
    assert main(["export", str(flat_zip), "--check-format"]) == 0

    # 2. Single-nested ZIP containing flat_with_manifest.zip
    nested_zip = tmp_path / "nested_with_manifest.zip"
    with zipfile.ZipFile(nested_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(flat_zip, "inner.zip")
    with Archive(nested_zip) as ar:
        assert ar.find("manifest-2026.json") == []
    assert main(["export", str(nested_zip), "--check-format"]) == 0


def test_direct_manifest_rejection_makes_zero_runtime_network_calls(tmp_path, monkeypatch):
    import socket
    import urllib.request

    def _forbid_network(*_args, **_kwargs):
        raise AssertionError("Unexpected runtime network call!")

    monkeypatch.setattr(socket, "create_connection", _forbid_network)
    monkeypatch.setattr(socket, "getaddrinfo", _forbid_network)
    monkeypatch.setattr(urllib.request, "urlopen", _forbid_network)

    manifest = tmp_path / "manifest-offline.json"
    manifest.write_text(
        json.dumps({"data_files": [{"export_url": "https://claude.ai/export/1/download/t"}]}),
        encoding="utf-8",
    )
    for argv in (
        ["inspect", str(manifest)],
        ["export", str(manifest), "-o", str(tmp_path / "o1")],
        ["extract", str(manifest), "-o", str(tmp_path / "o2"), "--yes"],
    ):
        with pytest.raises(SystemExit, match="cannot be fetched automatically"):
            main(argv)


def _cg_msg(
    nid: str,
    parent: str | None,
    role: str,
    text: str,
    *,
    ts: float = 1700000000.0,
    ct: str = "text",
    children: list[str] | None = None,
    extra_meta: dict | None = None,
    recipient: str | None = None,
) -> tuple[str, dict]:
    msg: dict = {
        "id": nid,
        "author": {"role": role},
        "create_time": ts,
        "content": {"content_type": ct, "parts": [text]} if ct == "text" else {"content_type": ct},
        "metadata": dict(extra_meta or {}),
    }
    if recipient is not None:
        msg["recipient"] = recipient
    return nid, {"id": nid, "parent": parent, "children": list(children or []), "message": msg}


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


def _rich_cg_conv(cid: str, title: str, topic: str) -> dict:
    root = {"id": "root", "parent": None, "children": ["u1"], "message": None}
    n1 = _cg_msg(
        "u1",
        "root",
        "user",
        f"We decided to standardize {topic} architecture with strict durability guarantees. " * 4,
        ts=1700000001.0,
        children=["a1"],
    )
    n2 = _cg_msg(
        "a1",
        "u1",
        "assistant",
        f"Standardizing {topic} with transactional storage and automated failover is sound. " * 4,
        ts=1700000002.0,
        children=["u2"],
    )
    n3 = _cg_msg(
        "u2",
        "a1",
        "user",
        f"Let's finalize the {topic} rollout plan and document the operational constraints.",
        ts=1700000003.0,
        children=["a2"],
    )
    n4 = _cg_msg(
        "a2",
        "u2",
        "assistant",
        f"Finalized {topic} rollout plan with zero-downtime migration steps and monitoring.",
        ts=1700000004.0,
    )
    mapping = {"root": root, n1[0]: n1[1], n2[0]: n2[1], n3[0]: n3[1], n4[0]: n4[1]}
    return _cg_conv_raw(cid, title, mapping, "a2")


def test_library_files_dict_id_and_normalized_name(tmp_path):
    src = tmp_path / "cg_lib"
    src.mkdir()
    (src / "library_files.json").write_text(
        json.dumps(
            [
                {
                    "id": {"id": "file-abc123", "partition_key": "pk-tenant-9"},
                    "normalized_name": "quarterly_report.pdf",
                    "mime_type": "application/pdf",
                    "file_size_bytes": 42000,
                }
            ]
        ),
        encoding="utf-8",
    )
    with Archive(src) as ar:
        media = catalog_archive_media(ar)
    assert len(media) == 1
    entry = media[0]
    assert entry["id"] == "file-abc123"
    assert entry["partition_key"] == "pk-tenant-9"
    assert entry["filename"] == "quarterly_report.pdf"
    assert entry["size_bytes"] == 42000
    assert "{" not in entry["filename"] and "{" not in str(entry["id"])


def test_download_manifest_detection_recognizes_manifests_and_ignores_exports(tmp_path):
    manifest_file = tmp_path / "manifest-v1.json"
    manifest_file.write_text(
        json.dumps(
            {
                "version": "1.0",
                "data_files": [
                    {
                        "category": "conversations",
                        "export_url": "https://claude.ai/export/0000/download/tok1",
                        "filename": "conversations-000.zip",
                    }
                ],
                "exports": [
                    {"export_url": "https://cdn.example.com/batch-1.zip", "filename": "batch-1.zip"}
                ],
                "batches": [{"download_url": "https://cdn.example.com/batch-2.zip"}],
            }
        ),
        encoding="utf-8",
    )
    assert archive_mod.is_download_manifest(manifest_file) is True

    # Real Claude conversations.json with a URL inside must NEVER be treated as a manifest!
    real_conv_file = tmp_path / "conversations.json"
    real_conv_file.write_text(
        json.dumps(
            [
                {
                    "uuid": "c-1",
                    "name": "Chat",
                    "url": "https://claude.ai/chat/c-1",
                    "chat_messages": [{"sender": "human", "text": "hi"}],
                }
            ]
        ),
        encoding="utf-8",
    )
    assert archive_mod.is_download_manifest(real_conv_file) is False


def test_zip_unpack_allows_high_ratio_repetitive_json_and_html(tmp_path):
    zpath = tmp_path / "repetitive.zip"
    # Repetitive JSON & HTML that easily exceeds 250x compression ratio
    huge_json = "[" + ",".join('{"k":"aaaaaaaaaaaaaaaaaaaaaaaa"}' for _ in range(25_000)) + "]"
    huge_html = "<html><body>" + ("<p>repeated chat line</p>" * 25_000) + "</body></html>"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("conversations.json", huge_json)
        zf.writestr("chat.html", huge_html)

    dest = tmp_path / "unpacked"
    dest.mkdir()
    budget = {"members": 0, "bytes": 0}
    archive_mod._safe_unpack_zip(zpath, dest, budget_state=budget)
    assert (dest / "conversations.json").is_file()
    assert (dest / "chat.html").is_file()


def test_appledouble_junk_ignored_and_single_nested_zip_unwrapped(tmp_path):
    # 1. Directory with AppleDouble ._* binary junk in projects/ -> zero parse warnings!
    src_dir = tmp_path / "macos_export"
    (src_dir / "projects").mkdir(parents=True)
    (src_dir / "__MACOSX").mkdir(parents=True)
    (src_dir / ".DS_Store").write_bytes(b"\x00\x00\x00\x01Bud1")
    (src_dir / "__MACOSX" / "._conversations.json").write_bytes(b"\x00\x05\x16\x07MacOS")
    (src_dir / "projects" / "._00000000-0000-4000-8000-000000000099.json").write_bytes(
        b"\x00\x05\x16\x07AppleDoubleBinaryJunk"
    )
    (src_dir / "conversations.json").write_text(
        json.dumps(
            [
                {
                    "uuid": "mac-c1",
                    "name": "Clean macOS Chat",
                    "created_at": "2026-12-01T10:00:00Z",
                    "updated_at": "2026-12-01T10:05:00Z",
                    "chat_messages": [
                        {"sender": "human", "text": "No AppleDouble errors please."},
                        {"sender": "assistant", "text": "Filtered cleanly."},
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    convs_dir = ClaudeParser().parse(src_dir)
    assert len(convs_dir) == 1
    assert convs_dir[0].id == "mac-c1"
    assert convs_dir[0].metadata.get("parse_warnings") == []

    # 2. Zip-inside-a-zip (+ __MACOSX/._* junk) transparently unwraps (depth cap = 1)
    inner_zip = tmp_path / "inner_export.zip"
    with zipfile.ZipFile(inner_zip, "w") as zf:
        zf.write(src_dir / "conversations.json", "conversations.json")
        zf.writestr("projects/._fake.json", b"\x00\x05\x16\x07junk")

    outer_zip = tmp_path / "outer_wrapper.zip"
    with zipfile.ZipFile(outer_zip, "w") as zf:
        zf.write(inner_zip, "nested/inner_export.zip")
        zf.writestr("__MACOSX/nested/._inner_export.zip", b"\x00\x05\x16\x07junk")
        zf.writestr(".DS_Store", b"junk")

    from liberate.parsers.registry import detect_and_parse

    convs_nested = detect_and_parse(outer_zip)
    assert len(convs_nested) == 1
    assert convs_nested[0].id == "mac-c1"

    # 3. Triple-nested zip respects depth cap = 1 (does NOT recurse infinitely)
    triple_zip = tmp_path / "triple_wrapper.zip"
    with zipfile.ZipFile(triple_zip, "w") as zf:
        zf.write(outer_zip, "outer_wrapper.zip")
    with Archive(triple_zip) as ar:
        assert ar.names() == ["nested/inner_export.zip"]


def test_non_manifests_zip_guards_and_library_partition_key_dedup(tmp_path):
    # 1. Non-manifest JSON exports with generic url/href MUST NOT be misclassified as manifests!
    for fname, payload in [
        ("projects.json", {"projects": [{"name": "Secret", "url": "https://evil.example/p.zip"}]}),
        (
            "library_files.json",
            {"files": [{"name": "doc.pdf", "href": "https://evil.example/doc.pdf"}]},
        ),
        (
            "artifacts.json",
            {"artifacts": [{"id": "a1", "visibility": "private", "url": "https://evil.example/a"}]},
        ),
        (
            "group_chats.json",
            {"chats": [{"id": "g1", "url": "https://evil.example/g", "messages": []}]},
        ),
        (
            "design_chat.json",
            [{"uuid": "d1", "url": "https://evil.example/d", "messages": []}],
        ),
    ]:
        f = tmp_path / fname
        f.write_text(json.dumps(payload), encoding="utf-8")
        assert archive_mod.is_download_manifest(f) is False, f"Misclassified {fname}!"

    # 2. High-ratio (>500x) space-padded JSON zip bomb MUST be rejected (no unbounded exemption!)
    bomb_zip = tmp_path / "json_bomb.zip"
    # 2 MiB of spaces inside JSON compresses ~1000:1 (>500x) with compress_size > 1024
    bomb_json = "[" + (" " * (2 * 1024 * 1024)) + "]"
    with zipfile.ZipFile(bomb_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("conversations.json", bomb_json)
    with pytest.raises(ValueError, match="compression ratio"):
        archive_mod._safe_unpack_zip(
            bomb_zip, tmp_path / "out_bomb", budget_state={"members": 0, "bytes": 0}
        )

    # 3. Unwrapped nested ZIP enforces max_unpack_bytes when reading inner members!
    inner_z = tmp_path / "inner_big.zip"
    with zipfile.ZipFile(inner_z, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("conversations.json", "x" * 20_000)
    outer_z = tmp_path / "outer_big.zip"
    with zipfile.ZipFile(outer_z, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(inner_z, "inner_big.zip")
    with Archive(outer_z, max_unpack_bytes=15_000) as ar:
        with pytest.raises(ValueError, match="byte budget"):
            ar.read("conversations.json")

    # 4. library_files.json deduplicates by (partition_key, id) and preserves size_bytes == 0
    lib_dir = tmp_path / "lib_pk"
    lib_dir.mkdir()
    (lib_dir / "library_files.json").write_text(
        json.dumps(
            [
                {
                    "id": {"id": "same-id", "partition_key": "pk-1"},
                    "normalized_name": "a.pdf",
                    "file_size_bytes": 0,
                },
                {
                    "id": {"id": "same-id", "partition_key": "pk-2"},
                    "normalized_name": "b.pdf",
                    "file_size_bytes": 123,
                },
            ]
        )
    )
    with Archive(lib_dir) as ar:
        lib_media = catalog_archive_media(ar)
    assert len(lib_media) == 2
    assert {m["partition_key"] for m in lib_media} == {"pk-1", "pk-2"}
    assert next(m for m in lib_media if m["partition_key"] == "pk-1")["size_bytes"] == 0


def test_damaged_shard_fails_cleanly_then_resumes_with_allow_partial(tmp_path, capsys):
    src = tmp_path / "damaged_export"
    src.mkdir()
    good = _rich_cg_conv("c-good", "Intact Conversation", "PostgreSQL")
    (src / "conversations-000.json").write_text(json.dumps([good]), encoding="utf-8")
    (src / "conversations-001.json").write_text('[{"id": "c-cut", "title": "Trun', encoding="utf-8")

    out = tmp_path / "out_damaged"
    rc1 = main(["export", str(src), "-o", str(out)])
    assert rc1 == 1
    err1 = capsys.readouterr().err
    assert "conversations-001.json" in err1
    assert "1 conversation(s) saved" in err1
    assert "download the export again" in err1.lower()
    # Must NOT print misleading [large] hint for a corrupt/truncated file!
    assert "penfield-liberate[large]" not in err1

    job1 = json.loads((out / "meta" / "job.json").read_text(encoding="utf-8"))
    assert job1["status"] == "in_progress"

    # Re-run exact same command + --allow-partial: MUST resume cleanly (not occupied error)!
    rc2 = main(["export", str(src), "-o", str(out), "--allow-partial"])
    assert rc2 == 0
    err2 = capsys.readouterr().err
    assert "Resuming interrupted export job" in err2
    assert "Warning (partial export):" in err2
    assert "conversations-001.json" in err2
    assert "1 conversation(s) saved" in err2

    job2 = json.loads((out / "meta" / "job.json").read_text(encoding="utf-8"))
    assert job2["status"] == "completed_partial"
    assert job2["damaged_files"] == ["conversations-001.json"]
    assert job2["saved_conversations"] == 1

    index_txt = (out / "vault" / "INDEX.md").read_text(encoding="utf-8")
    assert "completed_partial" in index_txt
    assert "conversations-001.json" in index_txt

    # Oversized shard (FileTooLargeError) DOES show [large] streaming hint separately
    src_big = tmp_path / "big_export"
    src_big.mkdir()
    (src_big / "conversations-000.json").write_text(json.dumps([good]), encoding="utf-8")
    (src_big / "conversations-001.json").write_text(json.dumps([good]), encoding="utf-8")
    orig_iter = Archive.iter_json_array

    def _fake_iter(self, name):
        if name.endswith("conversations-001.json"):
            raise FileTooLargeError("exceeded cap")
        return orig_iter(self, name)

    with mock.patch.object(Archive, "iter_json_array", _fake_iter):
        rc_big = main(["export", str(src_big), "-o", str(tmp_path / "out_big")])
    assert rc_big == 1
    err_big = capsys.readouterr().err
    assert "conversations-001.json" in err_big
    assert "penfield-liberate[large]" in err_big


def test_allow_partial_does_not_bypass_unreadable_shared_conversations(tmp_path):
    src = tmp_path / "bad_shared_partial"
    src.mkdir()
    (src / "conversations-000.json").write_text(
        json.dumps([_rich_cg_conv("c1", "Chat", "Redis")]), encoding="utf-8"
    )
    (src / "shared_conversations.json").write_text("{corrupt json", encoding="utf-8")

    with pytest.raises(SystemExit) as exc:
        main(["export", str(src), "-o", str(tmp_path / "out_sp"), "--allow-partial"])
    assert "shared_conversations.json" in str(exc.value)
    assert "--include-shared" in str(exc.value)
