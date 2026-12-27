# Contributing

Thanks for helping liberate people's knowledge. This is AGPL-3.0 software; contributions
are accepted under the same license.

## Development setup

```bash
git clone https://github.com/penfieldlabs/penfield-liberate
cd penfield-liberate
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev,extract,penfield]'
pytest -q
```

Python 3.10+.

## Before you push

CI runs these; run them locally first:

```bash
ruff check liberate tools tests
ruff format --check liberate tools tests
mypy liberate
pytest -q
```

- **Style:** `ruff` (lint + format), 100-col lines.
- **Types:** `mypy` (pragmatic config, see `pyproject.toml`; type the public surface and
  dataclasses — full strict is a non-goal for now).
- **Tests:** add tests with your change; keep the suite green. Network is always mocked.

## Adding a new source format (e.g. Gemini, Copilot)

The parser layer is modular by design — a new format is one file, no pipeline changes:

1. Create `liberate/parsers/<format>.py` implementing `BaseParser`
   (`detect(zip_path)` + `parse(zip_path) -> list[NormalizedConversation]`). See
   `chatgpt.py` / `claude.py` and the contract in `parsers/base.py`.
2. Register it in `liberate/parsers/registry.py` (add to `PARSERS` and `_BY_SOURCE`).
3. Add a CLI source flag in `liberate/cli.py` if you want an explicit selector.
4. Add a synthetic fixture + extend the format baseline so the drift detector covers it
   (see [docs/FORMAT-BASELINE.md](docs/FORMAT-BASELINE.md)), and add parser tests.

**Never commit real export data or secrets.** Only synthetic fixtures belong in the repo;
the `.gitignore` blocks real export files and the structural fingerprint is leak-scanned.

## Privacy & data

This tool handles people's private archives. Don't add code that logs conversation content,
sends it anywhere unexpected, or writes it outside the user's chosen output dir. Honor the
`do_not_remember` / shared opt-outs.

## Design decisions

Material decisions are recorded as ADRs in [`docs/adr/`](docs/adr/). If you change a
decision, add or update an ADR in the same PR.
