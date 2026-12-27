"""Build the committed format baseline from real exports (DEV tool, run locally).

Reads real export paths (which live OUTSIDE the repo, in a private dir), produces a
scrubbed structural union fingerprint, runs the privacy leak-scan, and writes
liberate/data/format_baseline.json (packaged with the wheel). CI never runs this —
it only consumes the committed baseline. Usage:

    python tools/build_baseline.py <export_path> [<export_path> ...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from liberate.fingerprint import fingerprint_path, leak_scan, union  # noqa: E402
from liberate.parsers.registry import detect_parser  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "liberate" / "data" / "format_baseline.json"


def main(paths: list[str]) -> int:
    # group exports by detected format; union per format (the baseline is per-format)
    groups: dict[str, list[dict]] = {}
    for p in paths:
        src = detect_parser(p).source
        groups.setdefault(src, []).append(fingerprint_path(p))
    base = {src: union(fps) for src, fps in groups.items()}

    leaks = [f"{src}:{ln}" for src, fp in base.items() for ln in leak_scan(fp)]
    if leaks:
        print("LEAK SCAN FAILED — refusing to write baseline:", file=sys.stderr)
        for ln in leaks:
            print("  " + ln, file=sys.stderr)
        return 1

    OUT.write_text(json.dumps(base, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Wrote {OUT} (formats: {sorted(base)})")
    for src, fp in base.items():
        print(
            f"  [{src}] files={len(fp['files'])} dirs={len(fp['dirs'])} "
            f"paths={len(fp['paths'])} enum-fields={len(fp['enums'])} "
            f"mechanisms={fp['artifact_mechanisms']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
