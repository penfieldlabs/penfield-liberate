"""Integration tests for native penfield-import v2.0.1 bundle & bridge delegation."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from liberate.cli import main
from liberate.extractors.consolidate import consolidate
from liberate.extractors.extract import Entity, ExtractedItem, ExtractionResult, Relationship
from liberate.ingest import bridge
from liberate.output.bundle import build_bundle
from liberate.output.vault import write_extracted, write_vault
from liberate.parsers.base import NormalizedConversation, NormalizedMessage

penfield_auth = pytest.importorskip("penfield_auth")
penfield_import = pytest.importorskip("penfield_import")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_rich_gold_vault(vault_dir: Path) -> Path:
    """Create a vault with Tier-0 crown jewels, distilled items, entities, rels, and >10K note."""
    convs = [
        NormalizedConversation(
            id="native-mem",
            source="claude",
            title="Claude Native Memory",
            created_at="2026-06-01T10:00:00Z",
            updated_at="2026-06-01T10:00:00Z",
            kind="native_memory",
            messages=[
                NormalizedMessage(
                    "system",
                    "User builds open-source local-first knowledge tools in Python and Rust.",
                )
            ],
            message_count=1,
        ),
        NormalizedConversation(
            id="raw-ore-chat",
            source="claude",
            title="Raw Ore Transcript",
            created_at="2026-06-02T10:00:00Z",
            updated_at="2026-06-02T10:05:00Z",
            kind="conversation",
            messages=[
                NormalizedMessage("user", "RAW_ORE_SHOULD_NOT_ENTER_GOLD_BUNDLE"),
                NormalizedMessage("assistant", "Acknowledged."),
            ],
            message_count=2,
        ),
    ]
    write_vault([(c, 0.8) for c in convs], convs, [], vault_dir)

    item_a = ExtractedItem(
        "fact",
        "Penfield bundle output strictly targets official schema_version 1.0.0.",
        source="claude",
        tags=["imported", "architecture", "penfield"],
    )
    item_b = ExtractedItem(
        "insight",
        "Deterministic ZIP timestamps and sorted JSON keys allow idempotent ZipCheckpoint resume. "
        + ("Detailed architectural rationale paragraph.\n\n" * 300),
        source="claude",
        tags=["imported", "determinism"],
    )
    ent = Entity("Penfield", "tool", ["Hosted semantic memory graph with native 1.0.0 ZIP import."])
    cons = consolidate(
        [
            ExtractionResult(
                "raw-ore-chat",
                items=[item_a, item_b],
                entities=[ent],
                relationships=[Relationship(item_a.id, item_b.id, "supports")],
            )
        ]
    )
    write_extracted(
        cons.items,
        cons.entities,
        cons.merge_candidates,
        vault_dir,
        relationships=cons.relationships,
    )
    return vault_dir


# ---------------------------------------------------------------------------
# 1. penfield_import.validate_zip_manifest() passes on real liberate bundles
# ---------------------------------------------------------------------------
def test_bundle_passes_penfield_import_validate_zip_manifest(tmp_path):
    vault = _build_rich_gold_vault(tmp_path / "vault")
    bundle_zip = tmp_path / "penfield-bundle.zip"
    stats = build_bundle(vault, bundle_zip)

    assert stats.memories == 4  # native_memory + 2 extracted items + 1 entity (raw ore excluded!)
    assert stats.artifacts == 1  # oversized insight (>10,000 chars) spilled to artifact
    assert stats.relationships == 2  # explicit supports + auto entity references
    assert stats.skipped_ore == 1
    if sys.platform != "win32":
        assert stat.S_IMODE(os.stat(bundle_zip).st_mode) == 0o600

    with zipfile.ZipFile(bundle_zip, "r") as zf:
        manifest = penfield_import.validate_zip_manifest(zf)
        assert manifest["schema_version"] == "1.0.0"
        assert manifest["source_tenant_id"] == "penfield-liberate"
        assert manifest["gold_only"] is True
        assert manifest["excluded_ore_count"] == 1
        assert manifest["counts"] == {
            "memories": 4,
            "relationships": 2,
            "contexts": 0,
            "artifacts": 1,
            "documents": 0,
        }
        # Artifact rows MUST omit content_type so penfield-import skips MIME mismatch checks!
        art_rows = [
            json.loads(ln)
            for ln in zf.read("artifacts.jsonl").decode("utf-8").splitlines()
            if ln.strip()
        ]
        assert len(art_rows) == 1
        assert "content_type" not in art_rows[0]
        assert set(art_rows[0].keys()) == {"path", "size_bytes", "sha256"}
        art_path = art_rows[0]["path"]
        # Oversized spilled-artifact summary memories MUST NOT emit server-stripped
        # metadata.artifact_path (breaks penfield-import readback verification); instead
        # they link the artifact via the content truncation footer.
        mem_rows = [
            json.loads(ln)
            for ln in zf.read("memories.jsonl").decode("utf-8").splitlines()
            if ln.strip()
        ]
        for row in mem_rows:
            assert "artifact_path" not in (row.get("metadata") or {})
        assert any(f"Full document: {art_path}]*" in row["content"] for row in mem_rows)
        # Raw Ore transcript MUST NOT be present in memories.jsonl!
        mems_raw = zf.read("memories.jsonl").decode("utf-8")
        assert "RAW_ORE_SHOULD_NOT_ENTER_GOLD_BUNDLE" not in mems_raw

    # Empty vault bundle also passes penfield_import.validate_zip_manifest(skip_if_empty=False)
    empty_vault = tmp_path / "empty_vault"
    empty_vault.mkdir()
    empty_zip = tmp_path / "empty-bundle.zip"
    empty_stats = build_bundle(empty_vault, empty_zip, skip_if_empty=False)
    assert empty_stats.memories == 0
    with zipfile.ZipFile(empty_zip, "r") as zf:
        empty_manifest = penfield_import.validate_zip_manifest(zf)
        assert empty_manifest["schema_version"] == "1.0.0"
        assert empty_manifest["counts"]["memories"] == 0


# ---------------------------------------------------------------------------
# 2. Deterministic ZIP bytes (exact same SHA-256 across rebuilds)
# ---------------------------------------------------------------------------
def test_bundle_deterministic_sha256_across_rebuilds(tmp_path):
    vault = _build_rich_gold_vault(tmp_path / "vault")
    z1 = tmp_path / "b1.zip"
    z2 = tmp_path / "b2.zip"
    build_bundle(vault, z1)
    build_bundle(vault, z2)
    assert _sha256_file(z1) == _sha256_file(z2)
    assert z1.read_bytes() == z2.read_bytes()


# ---------------------------------------------------------------------------
# 3. Real penfield_import --dry-run succeeds on liberate penfield-bundle.zip
# ---------------------------------------------------------------------------
def test_penfield_import_dry_run_succeeds_on_liberate_bundle(tmp_path, capsys):
    vault = _build_rich_gold_vault(tmp_path / "vault")
    bundle_zip = tmp_path / "penfield-bundle.zip"
    build_bundle(vault, bundle_zip)

    rc = penfield_import.run_zip_import(bundle_zip, None, dry_run=True)
    assert rc == 0
    out = capsys.readouterr().out
    assert "ZIP Import Dry Run" in out
    assert "schema 1.0.0" in out
    assert "Memories: 4" in out
    assert "Artifacts: 1" in out

    # Also works via `penfield-liberate push <bundle.zip> --dry-run`
    assert main(["push", str(bundle_zip), "--dry-run"]) == 0


# ---------------------------------------------------------------------------
# 4. Gold-only & DNR preflight refuses raw Ore and DNR rows
# ---------------------------------------------------------------------------
def test_bridge_preflight_refuses_raw_ore_and_dnr(tmp_path):
    vault = _build_rich_gold_vault(tmp_path / "vault")

    # Build a raw-included bundle (contains raw conversation Ore)
    raw_zip = tmp_path / "raw-bundle.zip"
    build_bundle(vault, raw_zip, include_raw_conversations=True)

    # Without --include-raw-conversations: MUST refuse before touching penfield_import!
    with pytest.raises(ValueError, match="raw source record"):
        bridge.push_bundle_zip(raw_zip, dry_run=True, include_raw_conversations=False)

    # With --include-raw-conversations: preflight passes and dry-run succeeds!
    assert bridge.push_bundle_zip(raw_zip, dry_run=True, include_raw_conversations=True) == 0

    # Direct ZIP with bare memory_type="conversation" (no metadata.note_type) also refused as Ore!
    bare_ore = tmp_path / "bare-ore.zip"
    with zipfile.ZipFile(bare_ore, "w") as zf:
        zf.writestr(
            "manifest.json",
            json.dumps(
                {
                    "schema_version": "1.0.0",
                    "source_tenant_id": "t",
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
            json.dumps({"id": "c1", "content": "Raw chat", "memory_type": "conversation"}) + "\n",
        )
        for sec in ("relationships", "contexts", "artifacts", "documents"):
            zf.writestr(f"{sec}.jsonl", "")
    with pytest.raises(ValueError, match="raw source record"):
        bridge.push_bundle_zip(bare_ore, dry_run=True, include_raw_conversations=False)

    # Handcrafted DNR row inside ZIP is ALWAYS refused by bridge preflight!
    dnr_zip = tmp_path / "dnr-bundle.zip"
    with zipfile.ZipFile(dnr_zip, "w") as zf:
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
                    "id": "dnr-1",
                    "content": "Private excluded note.",
                    "memory_type": "fact",
                    "metadata": {"note_type": "fact", "do_not_remember": True},
                }
            )
            + "\n",
        )
        for sec in ("relationships", "contexts", "artifacts", "documents"):
            zf.writestr(f"{sec}.jsonl", "")
    with pytest.raises(ValueError, match="do_not_remember"):
        bridge.push_bundle_zip(dnr_zip, dry_run=True, include_raw_conversations=True)

    # Symlinked bundle rejected!
    link_zip = tmp_path / "link.zip"
    try:
        link_zip.symlink_to(raw_zip)
    except OSError:
        if sys.platform != "win32":
            raise
    else:
        with pytest.raises(ValueError, match="symlink"):
            bridge.push_bundle_zip(link_zip, dry_run=True, include_raw_conversations=True)


# ---------------------------------------------------------------------------
# 5. push_vault builds deterministic Gold-only ZIP & cleans up temp dir
# ---------------------------------------------------------------------------
def test_push_vault_delegates_to_penfield_import_and_cleans_temp(tmp_path, monkeypatch):
    vault = _build_rich_gold_vault(tmp_path / "vault")
    observed: list[dict] = []

    def _fake_run_zip_import(
        zip_path, client, checkpoint_dir=None, dry_run=False, *, reset=False, client_factory=None
    ):
        assert zip_path.exists()
        with zipfile.ZipFile(zip_path, "r") as zf:
            manifest = penfield_import.validate_zip_manifest(zf)
        observed.append(
            {
                "zip_path": zip_path,
                "sha256": _sha256_file(zip_path),
                "checkpoint_dir": checkpoint_dir,
                "counts": manifest["counts"],
                "reset": reset,
                "has_factory": callable(client_factory),
            }
        )
        return 0

    monkeypatch.setattr(penfield_import, "run_zip_import", _fake_run_zip_import)

    rc1 = bridge.push_vault(vault, base_url="https://api.penfield.app")
    rc2 = bridge.push_vault(vault, base_url="https://api.penfield.app")
    assert rc1 == 0 and rc2 == 0
    assert len(observed) == 2
    # Deterministic SHA-256 across repeated push_vault calls -> ZipCheckpoint resumes cleanly!
    assert observed[0]["sha256"] == observed[1]["sha256"]
    assert observed[0]["counts"]["memories"] == 4
    assert observed[0]["checkpoint_dir"] == vault.resolve() / ".penfield-checkpoint"
    assert observed[0]["has_factory"] is True
    # Temporary ZIPs cleaned up after push_vault exits!
    assert not observed[0]["zip_path"].exists()
    assert not observed[1]["zip_path"].exists()


def test_push_non_tty_unauthenticated_fails_fast_without_device_poll(tmp_path, monkeypatch):
    vault = _build_rich_gold_vault(tmp_path / "vault")
    bundle_zip = tmp_path / "penfield-bundle.zip"
    build_bundle(vault, bundle_zip)

    monkeypatch.setattr(bridge, "OAUTH_CACHE_DIR", tmp_path / "empty_auth_cfg")
    monkeypatch.delenv("PENFIELD_API_KEY", raising=False)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(
        penfield_auth,
        "get_valid_token",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("must NOT poll in non-TTY!")),
    )

    rc = bridge.push_bundle_zip(
        bundle_zip,
        base_url="https://api.penfield.app",
        checkpoint_dir=tmp_path / "ckpt",
    )
    assert rc == 1


def test_push_non_tty_valid_token_uses_public_penfield_auth_api_only(tmp_path, monkeypatch):
    vault = _build_rich_gold_vault(tmp_path / "vault")
    bundle_zip = tmp_path / "penfield-bundle.zip"
    build_bundle(vault, bundle_zip)

    monkeypatch.setattr(bridge, "OAUTH_CACHE_DIR", tmp_path / "cfg")
    monkeypatch.delenv("PENFIELD_API_KEY", raising=False)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)

    seen_calls: list[str] = []
    monkeypatch.setattr(
        penfield_auth,
        "token_status",
        lambda _url: (seen_calls.append("token_status"), {"expired": False})[1],
    )
    monkeypatch.setattr(
        penfield_auth,
        "get_valid_token",
        lambda api_url="": (
            seen_calls.append(f"get_valid_token:{api_url}"),
            penfield_auth.AuthResult(access_token="pub-tok", refresh_token="rt", expires_in=900),
        )[1],
    )

    captured_clients: list[object] = []

    def _fake_run_zip_import(_zp, _cl, *, client_factory=None, **_kw):
        assert client_factory is not None
        captured_clients.append(client_factory())
        return 0

    monkeypatch.setattr(penfield_import, "run_zip_import", _fake_run_zip_import)

    rc = bridge.push_bundle_zip(
        bundle_zip,
        base_url="https://api.penfield.app",
        checkpoint_dir=tmp_path / "ckpt",
    )
    assert rc == 0
    assert seen_calls == ["token_status", "get_valid_token:https://api.penfield.app"]
    assert len(captured_clients) == 1


# ---------------------------------------------------------------------------
# 6. Auth CLI delegates cleanly to penfield_auth with public oauth_profile
# ---------------------------------------------------------------------------
def test_auth_cli_delegates_to_penfield_auth_with_profile(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(bridge, "OAUTH_CACHE_DIR", tmp_path / "cfg")
    calls: list[tuple[str, dict]] = []
    active_profile: dict[str, object] = {}

    orig_oauth_profile = penfield_auth.oauth_profile

    from contextlib import contextmanager

    @contextmanager
    def _spy_oauth_profile(client_name, cache_dir, scopes):
        active_profile.update(
            {"client_name": client_name, "cache_dir": cache_dir, "scopes": scopes}
        )
        with orig_oauth_profile(client_name, cache_dir, scopes):
            yield

    monkeypatch.setattr(penfield_auth, "oauth_profile", _spy_oauth_profile)

    def _fake_get_valid_token(api_url, force_reauth=False):
        calls.append(
            (
                "login",
                {
                    "api_url": api_url,
                    "force_reauth": force_reauth,
                    "client_name": active_profile["client_name"],
                    "cache_file": Path(str(active_profile["cache_dir"])) / "tokens.json",
                    "scopes": active_profile["scopes"],
                },
            )
        )
        return penfield_auth.AuthResult(access_token="tok", refresh_token="rt", expires_in=3600)

    def _fake_clear_tokens(api_url=None):
        calls.append(("logout", {"api_url": api_url, "client_name": active_profile["client_name"]}))
        return True

    def _fake_token_status(api_url):
        calls.append(("status", {"api_url": api_url, "client_name": active_profile["client_name"]}))
        return {
            "saved_at": "2026-12-21T00:00:00+00:00",
            "expires_in": 3600,
            "expired": False,
            "has_refresh_token": True,
            "has_client_id": True,
            "cache_file": str(Path(str(active_profile["cache_dir"])) / "tokens.json"),
        }

    monkeypatch.setattr(penfield_auth, "get_valid_token", _fake_get_valid_token)
    monkeypatch.setattr(penfield_auth, "clear_tokens", _fake_clear_tokens)
    monkeypatch.setattr(penfield_auth, "token_status", _fake_token_status)

    # --login --dev --reauth (interactive TTY required)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    assert main(["--login", "--dev", "--reauth"]) == 0
    assert calls[-1][0] == "login"
    assert calls[-1][1]["api_url"] == "https://api-dev.penfield.app"
    assert calls[-1][1]["force_reauth"] is True
    assert calls[-1][1]["client_name"] == "penfield-liberate"
    assert calls[-1][1]["cache_file"] == tmp_path / "cfg" / "tokens.json"
    assert calls[-1][1]["scopes"] == "read write offline_access"

    # --auth-status
    capsys.readouterr()
    assert main(["--auth-status"]) == 0
    assert "valid" in capsys.readouterr().out
    assert calls[-1] == (
        "status",
        {"api_url": "https://api.penfield.app", "client_name": "penfield-liberate"},
    )

    # --logout (single origin) and --logout --all-origins
    assert main(["--logout", "--dev"]) == 0
    assert calls[-1] == (
        "logout",
        {"api_url": "https://api-dev.penfield.app", "client_name": "penfield-liberate"},
    )
    assert main(["--logout", "--all-origins"]) == 0
    assert calls[-1] == ("logout", {"api_url": None, "client_name": "penfield-liberate"})

    # Mutual exclusion, --dry-run, --estimate-only, --all-origins without --logout, invalid URL
    with pytest.raises(SystemExit, match="mutually exclusive"):
        main(["--login", "--logout"])
    with pytest.raises(SystemExit, match="dry-run"):
        main(["--login", "--dry-run"])
    with pytest.raises(SystemExit, match="estimate-only"):
        main(["--auth-status", "--estimate-only"])
    with pytest.raises(SystemExit, match="all-origins"):
        main(["--auth-status", "--all-origins"])
    with pytest.raises(SystemExit, match="invalid Penfield API URL"):
        main(["--auth-status", "--api-base", "https://api.penfield.app/extra/path"])
    with pytest.raises(SystemExit, match="--api-key"):
        main(["--login", "--api-key", "some-key"])


# ---------------------------------------------------------------------------
# 7. Core PyYAML-only isolation (penfield_import/auth/httpx/ijson all None!)
# ---------------------------------------------------------------------------
def test_core_pyyaml_only_without_penfield_import_or_httpx(tmp_path):
    script = f"""
import json, sys, pathlib
for mod in ("penfield_import", "penfield_auth", "penfield_io", "httpx", "ijson", "markdown_it"):
    sys.modules[mod] = None
from liberate.cli import main

root = pathlib.Path({str(tmp_path)!r})
src = root / "src"
src.mkdir()
(src / "conversations.json").write_text(json.dumps([
    {{
        "uuid": "c1",
        "name": "Offline Liberation",
        "created_at": "2026-06-01T10:00:00Z",
        "updated_at": "2026-06-01T10:05:00Z",
        "chat_messages": [
            {{"sender": "human", "text": "We decided to keep core pyyaml-only."}},
            {{"sender": "assistant", "text": "Agreed."}},
        ],
    }}
]))
(src / "memories.json").write_text(
    json.dumps({{"conversations_memory": "User prefers local-first tools."}})
)
out = root / "out"
assert main(["inspect", str(src), "--json"]) == 0
assert main(["export", str(src), "-o", str(out), "--skill"]) == 0
assert main(["verify", str(out / "vault")]) == 0
assert main(["bundle", str(out / "vault"), "-o", str(root / "out.zip")]) == 0
"""
    res = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"PyYAML-only subprocess failed:\n{res.stderr}"
    # Double-check the bundle created in pure PyYAML-only mode validates under penfield_import!
    with zipfile.ZipFile(tmp_path / "out.zip", "r") as zf:
        manifest = penfield_import.validate_zip_manifest(zf)
        assert manifest["schema_version"] == "1.0.0"
        assert manifest["counts"]["memories"] == 1
