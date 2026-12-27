# Format baseline & drift detection

The export formats for ChatGPT and Claude are undocumented and change without notice.
This project pins a **structural baseline** of each format and ships a **drift detector**
so changes are caught loudly instead of silently corrupting imports. See
[ADR-0014](adr/ADR-0014-format-baseline.md) for the design and privacy guarantees.

## Pieces

| Artifact | What it is |
|----------|-----------|
| `liberate/data/format_baseline.json` | Per-format structural baseline (no content, no PII). The source of truth. |
| `tests/fixtures/synthetic/` | Fully synthetic exports that cover the baseline and round-trip through the parsers. |
| `liberate/fingerprint.py` | Fingerprint + diff + leak-scan engine. |
| `penfield-liberate --check-format <export>` | Drift detector for any export. |
| `tools/build_baseline.py`, `tools/build_synthetic.py` | Dev tools to regenerate both (run locally). |

## Checking an export for drift

```bash
penfield-liberate --check-format ~/Downloads/some-export.zip
```

- **`+ NEW vs baseline`** — the export has a content type / block type / file / artifact
  mechanism we have never seen. This is the signal: either the platform changed its
  format, or we missed a datatype. Exit code is `2` (so CI can gate on it).
- **informational: lacks N known features** — this export simply doesn't use some feature
  the baseline has. Normal for a single export; not drift.

## What the detector gates on

Drift = **additions** on the meaningful, privacy-safe dimensions: `content_type`,
content-block `type`, `files`, `dirs`, and artifact `mechanisms`. Deep structural paths
(third-party tool/render metadata) are reported informationally only — they are noisy and
not part of the conversation knowledge we extract.

## Maintenance ritual (when the detector fires on a new real export)

1. **Inspect** what the detector flagged (`--check-format`). Decide: is it a genuine new
   format element we should support, or noise?
2. **Update parsers** if the new element carries knowledge (e.g. a new artifact mechanism
   or content type).
3. **Regenerate the baseline** from the real exports you have (they live outside the repo):
   ```bash
   python tools/build_baseline.py <export1> <export2> ...
   ```
   This re-runs the leak-scan; it refuses to write if anything looks like PII.
4. **Regenerate the synthetic fixtures** so they still cover the (now larger) baseline:
   ```bash
   python tools/build_synthetic.py
   ```
5. **Run the suite** (`pytest`) — the coverage and round-trip tests must pass.
6. **Commit** the updated `format_baseline.json` and `tests/fixtures/synthetic/`.

## Privacy

The baseline and synthetic fixtures are the only conversation-shaped data in this repo,
and both are safe to be public: the baseline is structure-only and leak-scanned; the
fixtures are 100% fabricated. Real exports never enter the repository.
