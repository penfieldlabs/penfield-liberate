"""Format baseline + drift detector tests (ADR-0014).

Proves: the packaged per-format baseline is leak-free; the committed synthetic fixtures
cover it on the meaningful dimensions (content types, block types, files, mechanisms);
the synthetic fixtures round-trip through the parsers with zero warnings; and the
detector flags a genuinely new format element.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import sys
import zipfile
from pathlib import Path

import pytest

from liberate.cli import main
from liberate.drift import collect_drift
from liberate.fingerprint import (
    MEANINGFUL_DIMS,
    covers,
    diff,
    fingerprint_path,
    leak_scan,
    load_baseline,
)
from liberate.parsers.claude import ClaudeParser
from liberate.parsers.registry import detect_and_parse, detect_parser

FIX = Path(__file__).parent / "fixtures" / "synthetic"


def test_baseline_is_per_format_and_leak_free():
    base = load_baseline()
    assert set(base) >= {"chatgpt", "claude"}
    blob = json.dumps(base)
    assert not re.search(r"[\w.]+@[\w.]+\.\w+", blob), "email-like string in baseline"
    assert not re.search(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}", blob), (
        "uuid in baseline"
    )
    assert not re.search(r"\+?\d{10,}", blob), "phone-like string in baseline"
    for src, fp in base.items():
        assert leak_scan(fp) == [], f"{src}: {leak_scan(fp)}"


def test_synthetic_covers_baseline_per_format():
    base = load_baseline()
    syn = {"chatgpt": fingerprint_path(FIX / "chatgpt"), "claude": fingerprint_path(FIX / "claude")}
    for src in ("chatgpt", "claude"):
        missing = covers(syn[src], base[src], dims=MEANINGFUL_DIMS)
        assert missing == [], f"{src} synthetic misses baseline items: {missing}"


def test_synthetic_round_trips_with_zero_warnings():
    for src, p in [("chatgpt", FIX / "chatgpt"), ("claude", FIX / "claude")]:
        assert detect_parser(p).source == src
        convs = detect_and_parse(p)
        warns = [w for c in convs for w in c.metadata.get("parse_warnings", [])]
        assert warns == [], f"{src} synthetic produced warnings: {warns}"


def test_synthetic_artifacts_reconstructed():
    cl = detect_and_parse(FIX / "claude")
    arts = {a.title: a for c in cl for a in c.artifacts}
    assert "app.py" in arts  # create_file + str_replace replay
    assert arts["app.py"].content == "print('synthetic-v2')"
    assert any("widget" in (a.tool or "") for a in arts.values())  # show_widget mechanism


def test_detector_flags_new_content_type(tmp_path):
    conv = [
        {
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
                        "content": {"content_type": "canvas_v9_brandnew", "parts": ["x"]},
                    },
                },
            },
        }
    ]
    (tmp_path / "conversations-000.json").write_text(json.dumps(conv))
    report = diff(load_baseline()["chatgpt"], fingerprint_path(tmp_path))
    assert any("canvas_v9_brandnew" in a for a in report["added"]), report["added"]


def test_zip_and_dir_parse_equivalently(tmp_path):
    base = FIX / "claude"
    z = tmp_path / "claude.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for f in base.rglob("*"):
            if f.is_file():
                zf.write(f, f.relative_to(base))
    from_zip = {c.id for c in detect_and_parse(z)}
    from_dir = {c.id for c in detect_and_parse(base)}
    assert from_zip == from_dir and from_zip


SKELETON_PATH = Path(__file__).resolve().parent.parent / "tools" / "schema_skeleton.py"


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


def _load_skeleton_module():
    spec = importlib.util.spec_from_file_location("schema_skeleton", SKELETON_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["schema_skeleton"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_no_false_drift_alarm_on_handled_chatgpt_content_types(tmp_path, capsys):
    src = tmp_path / "cg_known"
    src.mkdir()
    conv = _cg_conv(
        "c-known",
        "Known Content Types",
        [
            _cg_msg("u1", "root", "user", "Run python and search", ts=1.0),
            _cg_msg(
                "a1",
                "u1",
                "assistant",
                "",
                ct="code",
                ts=2.0,
                extra_content={"language": "python", "text": "print(42)"},
            ),
            _cg_msg(
                "t1",
                "a1",
                "tool",
                "",
                ct="execution_output",
                ts=3.0,
                extra_content={"text": "42"},
            ),
            _cg_msg(
                "t2",
                "t1",
                "tool",
                "",
                ct="tether_quote",
                ts=4.0,
                extra_content={"title": "Docs", "url": "https://example.com", "text": "quote"},
            ),
        ],
    )
    (src / "conversations-000.json").write_text(json.dumps([conv]), encoding="utf-8")

    convs = detect_and_parse(src)
    drift = collect_drift(convs, export_path=src, source="chatgpt")
    assert drift.has_drift is False, drift.to_dict()

    out = tmp_path / "out_known"
    assert main(["export", str(src), "-o", str(out)]) == 0
    err = capsys.readouterr().err
    assert "Novel chatgpt export schema drift detected" not in err

    # Brand-new model_slug / default_model_slug MUST NOT trigger false schema drift alarms
    src_model = tmp_path / "cg_new_model"
    src_model.mkdir()
    conv_m = _cg_conv(
        "c-new-model",
        "Future Model Chat",
        [
            _cg_msg("u1", "root", "user", "Hello future model", ts=1.0),
            _cg_msg(
                "a1",
                "u1",
                "assistant",
                "Hello from gpt-99-ultra!",
                ts=2.0,
                extra_meta={"model_slug": "gpt-99-ultra"},
            ),
        ],
        extra={"default_model_slug": "gpt-99-ultra"},
    )
    (src_model / "conversations-000.json").write_text(json.dumps([conv_m]), encoding="utf-8")
    convs_m = detect_and_parse(src_model)
    drift_m = collect_drift(convs_m, export_path=src_model, source="chatgpt")
    assert drift_m.has_drift is False, drift_m.to_dict()
    assert drift_m.baseline_added == []

    out_m = tmp_path / "out_new_model"
    assert main(["export", str(src_model), "-o", str(out_m)]) == 0
    err_m = capsys.readouterr().err
    assert "Novel chatgpt export schema drift detected" not in err_m

    # Genuinely unknown content_type MUST still trigger schema drift
    src_unk = tmp_path / "cg_unknown_ct"
    src_unk.mkdir()
    conv_u = _cg_conv(
        "c-unk-ct",
        "Unknown Content Type",
        [
            _cg_msg("u1", "root", "user", "Check unknown block", ts=1.0),
            _cg_msg(
                "a1",
                "u1",
                "assistant",
                "",
                ct="future_hologram_widget",
                ts=2.0,
                extra_content={"payload": "opaque"},
            ),
        ],
    )
    (src_unk / "conversations-000.json").write_text(json.dumps([conv_u]), encoding="utf-8")
    convs_u = detect_and_parse(src_unk)
    drift_u = collect_drift(convs_u, export_path=src_unk, source="chatgpt")
    assert drift_u.has_drift is True
    assert drift_u.unknown_content_types or any(
        t.startswith("enum:content_type=") for t in drift_u.baseline_added
    )


def test_schema_skeleton_zero_content_zero_network_and_symlink_rejection(tmp_path):
    # 1. Static AST check: ZERO network imports in tools/schema_skeleton.py!
    tree = ast.parse(SKELETON_PATH.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    forbidden_net = {"urllib.request", "http", "http.client", "socket", "httpx", "requests", "ssl"}
    assert imported.isdisjoint(forbidden_net), f"Forbidden network import found: {imported}"

    mod = _load_skeleton_module()

    # 2. Signed URL manifest JSON: ZERO path segments text, ZERO query values/tokens!
    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(
        json.dumps(
            {
                "exports": [
                    {
                        "export_url": (
                            "https://storage.googleapis.com/private-user-bucket/"
                            "alice-secret-path/export.zip"
                            "?X-Goog-Signature=TOPSECRET_SIG_999&token=MY_ONE_USE_TOKEN"
                        ),
                        "note": "Alice confidential export note",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    res_manifest = mod.dump_skeleton(manifest_file)
    dumped_m = json.dumps(res_manifest)
    assert "storage.googleapis.com" in dumped_m
    assert "path_segments=3" in dumped_m
    assert "X-Goog-Signature" in dumped_m and "token" in dumped_m
    for secret in (
        "private-user-bucket",
        "alice-secret-path",
        "TOPSECRET_SIG_999",
        "MY_ONE_USE_TOKEN",
        "Alice",
        "confidential",
    ):
        assert secret not in dumped_m

    # 3. Directory & ZIP with known export files + personal files: ZERO user text or filenames!
    exp_dir = tmp_path / "export_dir"
    (exp_dir / "design_chats").mkdir(parents=True)
    (exp_dir / "conversations.json").write_text(
        json.dumps(
            [
                {
                    "uuid": "11111111-2222-4333-8444-555555555555",
                    "name": "Alice Confidential Salary Discussion",
                    "chat_messages": [
                        {"sender": "human", "text": "My SSN is 123-45-6789 and salary is 500k"}
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    (exp_dir / "design_chats" / "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee.json").write_text(
        json.dumps([{"title": "Secret Prototype"}]),
        encoding="utf-8",
    )
    (exp_dir / "alice_passport_scan.pdf").write_bytes(b"%PDF-1.4 secret")
    (exp_dir / "personal_diary.json").write_text(
        json.dumps({"secret_diary_key": "private thought"}),
        encoding="utf-8",
    )

    # Also pack the same files into a ZIP and verify identical zero-content guarantees
    exp_zip = tmp_path / "export.zip"
    with zipfile.ZipFile(exp_zip, "w") as zf:
        for f in exp_dir.rglob("*"):
            if f.is_file():
                zf.write(f, f.relative_to(exp_dir).as_posix())

    for target in (exp_dir, exp_zip):
        res = mod.dump_skeleton(target)
        text = json.dumps(res)
        assert "conversations.json" in res["inventory"]
        assert "design_chats/<id>.json" in res["inventory"]
        assert any(item.startswith("<file:ext=.pdf,bytes=") for item in res["inventory"])
        assert any(item.startswith("<file:ext=.json,bytes=") for item in res["inventory"])
        for forbidden in (
            "Alice",
            "Salary",
            "123-45-6789",
            "500k",
            "Secret Prototype",
            "alice_passport_scan",
            "personal_diary",
            "secret_diary_key",
            "aaaaaaaa-bbbb",
        ):
            assert forbidden not in text

    # 4. Symlinks rejected (top-level symlink, nested directory symlink, and ZIP symlink member)
    top_link = tmp_path / "link.json"
    try:
        top_link.symlink_to(manifest_file)
    except OSError:
        if sys.platform != "win32":
            raise
    else:
        with pytest.raises(ValueError, match="symlink"):
            mod.dump_skeleton(top_link)

        bad_dir = tmp_path / "dir_with_symlink"
        bad_dir.mkdir()
        (bad_dir / "conversations.json").symlink_to(manifest_file)
        with pytest.raises(ValueError, match="symlink"):
            mod.dump_skeleton(bad_dir)

    bad_zip = tmp_path / "zip_with_symlink.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zi = zipfile.ZipInfo("conversations.json")
        zi.create_system = 3
        zi.external_attr = 0o120777 << 16
        zf.writestr(zi, "/etc/passwd")
    with pytest.raises(ValueError, match="symlink"):
        mod.dump_skeleton(bad_zip)


def test_schema_skeleton_strips_hosts_inside_conversations_and_deep_nodes(tmp_path):
    mod = _load_skeleton_module()

    # 1. Shallow manifest keeps host + query_keys, deep nested URL (> depth 3) strips host!
    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(
        json.dumps(
            {
                "data_files": [
                    {
                        "export_url": "https://claude.ai/api/exports/secret-tok?sig=123",
                        "nested": {
                            "deep": {
                                "url": "https://deep-private-host.internal/a/b?k=v",
                            }
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    m_res = mod.dump_skeleton(manifest_file)
    m_text = json.dumps(m_res)
    assert "host=claude.ai" in m_text
    assert "deep-private-host.internal" not in m_text
    assert "<url:scheme=https,path_segments=2>" in m_text

    # 2. Inside conversations.json, NEVER emit hostnames (zero browsing-history leakage!)
    exp_dir = tmp_path / "conv_urls"
    exp_dir.mkdir()
    (exp_dir / "conversations.json").write_text(
        json.dumps(
            [
                {
                    "uuid": "c-url-1",
                    "link": "https://private-intranet.corp/hr/compensation",
                    "chat_messages": [
                        {
                            "sender": "human",
                            "text": "https://secret-medical-portal.example/patient/99",
                        }
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    c_res = mod.dump_skeleton(exp_dir)
    c_text = json.dumps(c_res)
    assert "private-intranet.corp" not in c_text
    assert "secret-medical-portal.example" not in c_text
    assert "<url:scheme=https,path_segments=2>" in c_text


def test_schema_skeleton_keys_shards_hosts_malformed_url_and_zip_caps(tmp_path):
    mod = _load_skeleton_module()

    # 1. Opaque keys, tool payloads, dynamic maps, non-identifier keys, strict shards, malformed URL
    exp = tmp_path / "hardened_exp"
    exp.mkdir()
    (exp / "conversations-000.json").write_text(
        json.dumps(
            [
                {
                    "uuid": "c1",
                    "safe_urls": {"https://secret.corp/hr": "nope"},
                    "citations": {"john.doe@acme.com": "nope"},
                    "bad/path/key": "http://[invalid",
                    "123456": "numeric_key",
                    "chat_messages": [
                        {
                            "content": [
                                {
                                    "type": "tool_use",
                                    "name": "mcp",
                                    "input": {"alice_tax_return_2025": "secret"},
                                }
                            ]
                        }
                    ],
                }
            ]
        )
    )
    (exp / "memories.json").write_text(
        json.dumps([{"conversations_memory": {"/people/alice-smith-diagnosis.md": "secret"}}])
    )
    (exp / "conversation_asset_file_names.json").write_text(
        json.dumps({"alice_tax_return_2025": "tax.pdf"})
    )
    # Non-numeric conversations-* filename MUST NOT leak!
    (exp / "conversations-alice-medical-2026.json").write_text(json.dumps({"x": 1}))

    res = mod.dump_skeleton(exp)
    text = json.dumps(res)
    assert "conversations-<N>.json" in res["inventory"]
    assert "conversations-alice-medical-2026.json" not in text
    for forbidden in (
        "secret.corp",
        "john.doe@acme.com",
        "bad/path/key",
        "123456",
        "alice_tax_return_2025",
        "alice-smith-diagnosis",
        "alice-medical",
    ):
        assert forbidden not in text

    # 2. Standalone non-manifest JSON MUST NOT leak hostnames or arbitrary query keys!
    single_non_manifest = tmp_path / "group_chats.json"
    single_non_manifest.write_text(
        json.dumps([{"link": "https://secret-medical.example/patient/99?alice_id=1"}])
    )
    nm_text = json.dumps(mod.dump_skeleton(single_non_manifest))
    assert "secret-medical.example" not in nm_text
    assert "alice_id" not in nm_text

    # 3. Validated manifest restricts arbitrary query keys to "<param>" while keeping signing keys
    man_file = tmp_path / "manifest.json"
    man_file.write_text(
        json.dumps(
            {
                "data_files": [
                    {
                        "export_url": (
                            "https://claude.ai/api/e?X-Goog-Signature=abc&alice_secret_param=1"
                        )
                    }
                ]
            }
        )
    )
    man_text = json.dumps(mod.dump_skeleton(man_file))
    assert "host=claude.ai" in man_text
    assert "X-Goog-Signature" in man_text
    assert "alice_secret_param" not in man_text

    # 4. ZIP decompression caps enforced (rejects oversized / high-ratio ZIP members!)
    big_zip = tmp_path / "oversized.zip"
    with zipfile.ZipFile(big_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("conversations.json", "[" + (" " * 50_000) + "]")
    with pytest.raises(ValueError, match="byte limit"):
        mod.dump_skeleton(big_zip, max_file_bytes=10_000)


def test_drift_model_slug_strictly_scoped_and_rejects_pii_slugs():
    from liberate.drift import _sanitize_baseline_added_item, _sanitize_warning

    # Legitimate model slug admitted ONLY for model_slug / default_model_slug
    assert (
        _sanitize_baseline_added_item("enum:model_slug=gpt-6-mini") == "enum:model_slug=gpt-6-mini"
    )
    assert (
        _sanitize_baseline_added_item("enum:default_model_slug=o3-mini")
        == "enum:default_model_slug=o3-mini"
    )

    # PII-bearing pseudo-model-slug MUST be hashed (never echoed verbatim!)
    bad_slug = _sanitize_baseline_added_item("enum:model_slug=gpt-alice-5551234567")
    assert bad_slug is not None and bad_slug.startswith("enum:model_slug=hash:")
    assert "alice" not in bad_slug and "5551234567" not in bad_slug

    # Model slug MUST NOT be admitted verbatim on non-model fields (type, block.type, content_type)
    non_model = _sanitize_baseline_added_item("enum:type=gpt-5")
    assert non_model is not None and non_model.startswith("enum:type=hash:")
    _cat, btok, _ctok = _sanitize_warning("FORMAT_DRIFT block.type='gpt-5'")
    assert btok is not None and btok.startswith("hash:")


def test_schema_skeleton_toolcall_without_type_and_recursive_dynamic_maps(tmp_path):
    mod = _load_skeleton_module()

    exp = tmp_path / "exp_deep_dyn"
    (exp / "design_chats").mkdir(parents=True)
    (exp / "design_chats" / "00000000-0000-4000-8000-000000000077.json").write_text(
        json.dumps(
            [
                {
                    "uuid": "dc-77",
                    "messages": [
                        {
                            "role": "assistant",
                            "content": {
                                "contentBlocks": [
                                    {
                                        # toolCall with NO "type" field!
                                        "toolCall": {
                                            "name": "mcp_tool",
                                            "input": {"alice_secret_field": "x"},
                                            "arguments": {"bob_secret_arg": "y"},
                                        }
                                    }
                                ]
                            },
                        }
                    ],
                }
            ]
        )
    )
    (exp / "memories.json").write_text(
        json.dumps(
            [
                {
                    "conversations_memory": {
                        "nested_folder": {"alice_medical_note": "x"},
                        "entries": [{"bob_tax_note": "y"}],
                    },
                    "project_memories": {
                        "proj_a": {"charlie_salary_key": "z"},
                    },
                }
            ]
        )
    )

    res = mod.dump_skeleton(exp)
    text = json.dumps(res)
    for forbidden in (
        "alice_secret_field",
        "bob_secret_arg",
        "nested_folder",
        "alice_medical_note",
        "bob_tax_note",
        "proj_a",
        "charlie_salary_key",
    ):
        assert forbidden not in text
    assert "<opaque_tool_payload>" in text


def test_claude_classic_artifact_mechanisms_zero_drift(tmp_path):
    from liberate.drift import collect_drift

    # Clean Claude export with classic `artifact` + `artifacts` mechanisms emits ZERO drift!
    src = tmp_path / "cl_art_mech"
    src.mkdir()
    (src / "conversations.json").write_text(
        json.dumps(
            [
                {
                    "uuid": "c-mech-1",
                    "name": "Classic Artifacts",
                    "created_at": "2026-12-20T10:00:00Z",
                    "updated_at": "2026-12-20T10:01:00Z",
                    "chat_messages": [
                        {"sender": "human", "text": "Build an artifact."},
                        {
                            "sender": "assistant",
                            "text": "Done.",
                            "content": [
                                {"type": "text", "text": "Done."},
                                {
                                    "type": "tool_use",
                                    "name": "artifacts",
                                    "input": {"title": "Doc 1", "content": "hello"},
                                },
                                {
                                    "type": "tool_use",
                                    "name": "artifact",
                                    "input": {"title": "Doc 2", "content": "world"},
                                },
                            ],
                        },
                    ],
                }
            ]
        )
    )
    convs = ClaudeParser().parse(src)
    drift = collect_drift(convs, export_path=src, source="claude")
    assert drift.has_drift is False
