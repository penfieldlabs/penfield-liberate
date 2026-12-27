# ADR-0014: Format baseline and drift detection

**Status:** Accepted

**Decision:** Maintain a committed, per-format *structural baseline* of the ChatGPT and
Claude export formats, plus fully synthetic fixtures proven to cover it, and a drift
detector (`--check-format`) that flags when a real export contains something new.

**Context:** Both export formats are undocumented and change without notice (ADR-0013).
We need to (a) test parsers against realistic data without committing anyone's private
export, and (b) know immediately when a platform changes its format or when we missed a
datatype.

**How it works:**
- **Fingerprint** (`liberate/fingerprint.py`): the structural shape of an export — key
  paths, value types, and format-constant enum values (content types, block types,
  roles, model slugs, mime types) — with **no content and no PII**. Privacy safeguards:
  opaque id keys collapse to `{*}`; tool names are bucketed (recognized artifact
  mechanisms kept, all other integration names dropped); render/citation/widget blobs are
  recorded as present but never descended into; an automated leak-scan rejects any
  email/uuid/long free-text before a baseline is written.
- **Baseline** (`liberate/data/format_baseline.json`): the per-format union fingerprint
  over the real exports we have. The source of truth for "what the format looked like."
- **Synthetic fixtures** (`tests/fixtures/synthetic/`): 100% fake exports that exercise
  at least one of every enum, file, dir, and artifact mechanism in the baseline. A test
  proves they cover the baseline on these meaningful dimensions, and that they round-trip
  through the parsers with zero warnings — making parser tests real, not mocked.
- **Detector** (`penfield-liberate --check-format export.zip`): fingerprints an export,
  detects its format, and diffs against that format's baseline. **New** content types /
  block types / files / mechanisms are flagged as possible drift (exit code 2 for CI).
  Items the export merely lacks are informational (a single export need not use every
  feature). Deep structural paths are reported informationally, not gated (third-party
  metadata is noisy and not what we parse).

**Rationale:** This turns silent format drift into a loud CI signal, gives us a faithful
test corpus that is safe to make public, and documents the v0.1.0 format as executable
fixtures.

**Maintenance ritual (when the detector fires):** see `docs/FORMAT-BASELINE.md`.

**Tools (run locally against real exports, which live outside the repo):**
- `python tools/build_baseline.py <export>...` — regenerate the baseline (leak-scanned).
- `python tools/build_synthetic.py` — regenerate the synthetic fixtures.
