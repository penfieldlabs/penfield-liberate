"""Robustness tests for corrupt input, missing timestamps, auth/error handling,
vault artifact rendering, and checkpoint resume."""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

import pytest
import yaml

from liberate.output.vault import write_file
from liberate.parsers.base import EmbeddedArtifact, NormalizedConversation, NormalizedMessage
from liberate.parsers.chatgpt import ChatGPTParser


# -- corrupt / malformed input ----------------------------------------
def test_non_zip_detect_is_false(tmp_path):
    bad = tmp_path / "bad.zip"
    bad.write_bytes(b"not a zip file")
    assert ChatGPTParser.detect(bad) is False


def test_malformed_shard_does_not_crash(tmp_path):
    z = tmp_path / "c.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("conversations-000.json", "{ this is : not json ]")
    convs = ChatGPTParser().parse(z)  # must not raise
    assert isinstance(convs, list)
    assert any("parse error" in w for c in convs for w in c.metadata.get("parse_warnings", []))


def test_missing_timestamps_resilient(tmp_path):
    conv = [
        {
            "id": "x",
            "title": "t",
            "create_time": 0,
            "update_time": None,
            "current_node": "a",
            "mapping": {
                "r": {"id": "r", "parent": None, "children": ["a"], "message": None},
                "a": {
                    "id": "a",
                    "parent": "r",
                    "children": [],
                    "message": {
                        "id": "a",
                        "author": {"role": "user", "name": None},
                        "create_time": None,
                        "content": {"content_type": "text", "parts": ["hello there friend"]},
                    },
                },
            },
        }
    ]
    d = tmp_path / "cg"
    d.mkdir()
    (d / "conversations-000.json").write_text(json.dumps(conv))
    out = ChatGPTParser().parse(d)
    assert out and out[0].created_at == ""  # missing -> empty, no crash
    assert out[0].messages[0].timestamp is None


# -- vault artifact rendering -----------------------------------------
def test_vault_renders_artifacts(tmp_path):
    conv = NormalizedConversation(
        id="a",
        source="claude",
        title="T",
        created_at="",
        updated_at="",
        messages=[NormalizedMessage("user", "hi")],
        artifacts=[
            EmbeddedArtifact(
                title="app.py",
                content="print(1)",
                source_message_index=0,
                tool="create_file",
                media_type="py",
            )
        ],
    )
    txt = write_file(conv, tmp_path, 0.5).read_text(encoding="utf-8")
    assert "## Artifacts" in txt
    assert "app.py" in txt and "print(1)" in txt and "```py" in txt


# -- dev / api-base targeting -----------------------------------------
def test_resolve_base_dev_override_default():
    from types import SimpleNamespace

    from liberate.cli import _resolve_base
    from liberate.ingest import bridge

    assert _resolve_base(SimpleNamespace(api_base=None, dev=True)) == "https://api-dev.penfield.app"
    # explicit --api-base wins over --dev
    assert (
        _resolve_base(SimpleNamespace(api_base="https://x.example", dev=True))
        == "https://x.example"
    )
    # default falls back to env/prod
    assert _resolve_base(SimpleNamespace(api_base=None, dev=False)) == bridge.API_BASE


# -- design_chats (different schema: role/contentBlocks, not sender/text/list) ---------
def test_design_chats_parsed_not_dropped(tmp_path):
    from liberate.parsers.claude import ClaudeParser

    d = tmp_path / "claude"
    (d / "design_chats").mkdir(parents=True)
    dc = {
        "uuid": "dc1",
        "title": "Design",
        "created_at": "2026-01-01T00:00:00Z",
        "updated_at": "",
        "messages": [
            {
                "uuid": "m1",
                "role": "user",
                "parent_message_uuid": None,
                "content": {
                    "role": "user",
                    "content": "design a logo",
                    "contentBlocks": [{"type": "text", "text": "design a logo"}],
                },
            },
            {
                "uuid": "m2",
                "role": "assistant",
                "parent_message_uuid": "m1",
                "content": {
                    "role": "assistant",
                    "content": "here is a concept",
                    "contentBlocks": [],
                },
            },
        ],
    }
    (d / "design_chats" / "dc1.json").write_text(json.dumps(dc))
    convs = ClaudeParser().parse(d)
    dchats = [c for c in convs if c.metadata.get("design_chat")]
    assert len(dchats) == 1
    c = dchats[0]
    assert c.message_count == 2
    assert c.messages[0].role == "user" and "logo" in c.messages[0].content
    assert c.messages[1].role == "assistant"


# -- ChatGPT conversations.json as a single object (non-array) -------------------------
def test_chatgpt_non_array_does_not_crash(tmp_path):
    d = tmp_path / "cg"
    d.mkdir()
    conv = {
        "id": "x",
        "title": "t",
        "create_time": 1.0,
        "update_time": 1.0,
        "current_node": "a",
        "mapping": {
            "r": {"id": "r", "parent": None, "children": ["a"], "message": None},
            "a": {
                "id": "a",
                "parent": "r",
                "children": [],
                "message": {
                    "id": "a",
                    "author": {"role": "user", "name": None},
                    "create_time": 1.0,
                    "content": {"content_type": "text", "parts": ["hi there friend"]},
                },
            },
        },
    }
    (d / "conversations-000.json").write_text(json.dumps(conv))  # a dict, not a list
    out = ChatGPTParser().parse(d)  # must not raise
    assert any(c.id == "x" for c in out)


# -- both source flags is an error, not a silent drop ---------------------------------
def test_both_source_flags_error():
    from types import SimpleNamespace

    from liberate.cli import _resolve_source

    with pytest.raises(SystemExit):
        _resolve_source(SimpleNamespace(chatgpt="a.zip", claude_export="b.zip", path=None))


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_ci_hardened_and_gitignore_protects_output_dirs():
    repo = Path(__file__).resolve().parent.parent
    ci_text = (repo / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "permissions:\n  contents: read" in ci_text
    assert "fetch-depth: 0" in ci_text
    assert "gitleaks" in ci_text
    uses_refs = re.findall(r"uses:\s*(\S+)", ci_text)
    assert uses_refs
    for ref in uses_refs:
        assert re.search(r"@[0-9a-f]{40}$", ref), f"Action not pinned to full SHA: {ref}"

    gi_lines = {
        line.strip()
        for line in (repo / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for d in ("liberated/", "archive/", "workspace/", "distilled/", "local-notes/"):
        assert d in gi_lines, f"{d} missing from .gitignore"


def test_ci_cross_platform_matrix_and_release_workflow_hardened():
    ci_raw = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    ci = yaml.safe_load(ci_raw)
    test_job = ci["jobs"]["test"]
    assert test_job["strategy"]["fail-fast"] is False
    matrix = test_job["strategy"]["matrix"]
    assert set(matrix["os"]) == {"ubuntu-latest", "macos-latest", "windows-latest"}
    assert set(matrix["python-version"]) == {"3.10", "3.11", "3.12", "3.13"}
    test_runs = [str(s.get("run", "")) for s in test_job["steps"]]
    assert any("pytest -rs" in r for r in test_runs)

    qs_job = ci["jobs"]["quickstart-smoke"]
    assert qs_job["strategy"]["fail-fast"] is False
    assert set(qs_job["strategy"]["matrix"]["os"]) == {
        "ubuntu-latest",
        "macos-latest",
        "windows-latest",
    }
    qs_runs = "\n".join(str(s.get("run", "")) for s in qs_job["steps"])
    assert "pip install ." in qs_runs
    assert "penfield-liberate inspect" in qs_runs
    assert "penfield-liberate export" in qs_runs
    assert "penfield-liberate verify" in qs_runs

    assert ci["jobs"]["lint"]["runs-on"] == "ubuntu-latest"
    assert ci["jobs"]["core-pyyaml-only"]["runs-on"] == "ubuntu-latest"
    assert ci["jobs"]["secrets"]["runs-on"] == "ubuntu-latest"

    rel_raw = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    rel = yaml.safe_load(rel_raw)
    assert "permissions" in rel
    assert rel["jobs"]["build"]["permissions"] == {"contents": "read"}
    uses_lines = [ln.strip() for ln in rel_raw.splitlines() if "uses:" in ln]
    assert uses_lines
    for ln in uses_lines:
        assert re.search(r"@[0-9a-f]{40}\b", ln), f"Unpinned action in release.yml: {ln}"

    pub_raw = (REPO_ROOT / ".github" / "workflows" / "publish.yml").read_text(encoding="utf-8")
    pub = yaml.safe_load(pub_raw)
    assert pub["permissions"] == {}
    assert pub["jobs"]["verify"]["permissions"] == {"contents": "read", "actions": "read"}
    assert pub["jobs"]["publish"]["needs"] == "verify"
    assert pub["jobs"]["publish"]["environment"] == "pypi"
    assert pub["jobs"]["publish"]["permissions"] == {"id-token": "write"}
    pub_uses = [ln.strip() for ln in pub_raw.splitlines() if "uses:" in ln]
    assert pub_uses
    for ln in pub_uses:
        assert re.search(r"@[0-9a-f]{40}\b", ln), f"Unpinned action in publish.yml: {ln}"
