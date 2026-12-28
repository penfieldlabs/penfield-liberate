# Penfield Liberate

**Your conversations. Your knowledge. Your files.**

Turn a Claude or ChatGPT data export into a folder of Markdown notes you can search, edit, and take anywhere. Open it in Obsidian, read it in a text editor, or use it with an AI tool of your choice.

**The default export runs offline.** No account, plugin, API key, or AI model is required. Penfield is optional.

## Get started

Start in a private folder outside any public repository.

**Homebrew (macOS / Linux):**

```bash
brew install penfieldlabs/tap/penfield-liberate
```

Homebrew installs the offline core and optional Penfield import support (`[penfield]`) in an isolated environment (core export still runs offline). If you need `[large]` or `[extract]`, use `pipx` or a Python virtual environment.

**Python (`pipx` or `pip`, Python 3.10+):**

```bash
pipx install penfield-liberate
```

Or in a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install penfield-liberate
```

On Windows, replace the two environment commands with `py -m venv .venv` and `.\.venv\Scripts\Activate.ps1` in PowerShell.

For large ChatGPT exports, install streaming support before exporting with `python -m pip install 'penfield-liberate[large]'` (or `pipx inject penfield-liberate ijson` with `pipx`).

Export parsing is 100% offline. Replace `export.zip` with the path to your export:
- a folder containing downloaded component `.zip` files (no manual unzipping needed),
- a single or multi-component `.zip` archive, or
- an already-extracted directory.

For Claude exports containing multiple downloads, save all ZIP files in one folder and point Liberate at that folder. No manual extraction required.

```bash
penfield-liberate inspect export.zip
penfield-liberate export export.zip -o archive
penfield-liberate verify archive/vault
```

**Open `archive/vault/INDEX.md`** in your editor, or open `archive/vault` as a vault in Obsidian. The whole `vault` folder is portable.

## What's in the vault

Each conversation gets its own Markdown file. Liberate also preserves Claude projects, documents, memories, design chats, Claude Code cloud sessions, artifacts, ChatGPT group chats, and custom instructions when present.

By default, Liberate exports the active branch of each conversation (use `--include-branches` to append alternate branches). Referenced media is logged in `meta/media_manifest.json` with in-note placeholders. ChatGPT Canvas recovery is best-effort: malformed or skipped updates preserve the last recoverable document version, mark affected artifact notes incomplete, and log a warning. Remote image embeds in imported prose are converted to plain links by default (`--allow-remote-images` opts out). Conversion is best-effort: in rare malformed Markdown (such as an unclosed code block inside a list), a remote image may stay live. To be certain, block remote content in your viewer.

Liberate supports **24 relationship types**. A planting plan, for example, is part of a garden redesign. That connection appears both in the note and in its YAML metadata.

```markdown
---
part_of:
  - "[[garden-redesign]]"
---

# Planting plan

- → [[garden-redesign|Garden redesign @part_of]]
```

The format follows [Interoperable Context](https://interoperable.md/) and [Wikilink Types](https://github.com/penfieldlabs/obsidian-wikilink-types) conventions. See the [vault schema](docs/VAULT-SCHEMA.md) for all 24 types.

After editing, run `penfield-liberate verify archive/vault` to check your notes. Use `penfield-liberate consolidate archive/vault` to apply repairs and rebuild the index and graph report.

## Privacy and recovery

- **One export per folder.** Choose a fresh output folder for each archive. Liberate won't merge a new export into an existing vault.
- **Interrupted or damaged export?** Run the same command with the same input and options to resume. Keep the `meta` folder beside `vault` until the job finishes. If an export file is damaged, re-run with `--allow-partial` to keep intact conversations.
- **Source exclusions.** Liberate skips records marked “do not remember” and counts any it skips because the flag is unclear. Shared conversations are excluded by default (`--include-shared` includes them). Group chats stay local unless `--include-group-chats` is passed to extraction.
- **Format changes.** If Liberate detects an unfamiliar export format, it can record structural changes in `meta/drift_report.json` without including conversation text.
- **Keep your files private.** Output folders are created with `0700` permissions on POSIX (`0600` for manifests and caches). Notes can contain sensitive text from your conversations, and Liberate does not redact secrets. Keep the original ZIP as a backup. See [SECURITY.md](SECURITY.md) for details.

## Optional ways to find connections

Liberate can turn selected conversations into notes about decisions, reasoning, preferences, and lessons learned, with links back to their sources. Review the results against the original conversations.

### Use Claude Code or Codex CLI

```bash
penfield-liberate export export.zip -o workspace --skill
```

Open `workspace` in your agent and ask it to **read SKILL.md and process the next unfinished batch**. Progress is saved in `staging/progress.json`.

Preparing batches runs offline. Your agent processes them using its configured model, which may send conversation text to a cloud provider. No separate extraction API key is required.

### Use a model directly

Install extraction support with `python -m pip install 'penfield-liberate[extract]'` (or `pipx inject penfield-liberate httpx` with `pipx`):

```bash
penfield-liberate extract export.zip -o distilled --estimate-only
```

The estimate runs offline. For cloud extraction, set `OPENROUTER_API_KEY` and repeat the command without `--estimate-only`. Liberate asks for confirmation before sending selected content to OpenRouter. For OpenAI, set `OPENAI_API_KEY` and add `--llm-provider openai`. Use `--max-calls` and `--max-cost` to cap requests or estimated spend; if a cap is hit, raise it and re-run to resume from cache.

For local extraction, start Ollama and replace `llama3.1` with an installed model.

```bash
penfield-liberate extract export.zip -o local-notes --llm-provider ollama --llm-model llama3.1
```

## Optional Penfield import

Build a ZIP locally from the vault you want to import. Replace `archive/vault` with `workspace/vault`, `distilled/vault`, or `local-notes/vault` as appropriate.

```bash
penfield-liberate bundle archive/vault -o penfield-bundle.zip
```

The default bundle includes extracted notes, native memories, project notes, and custom instructions. Raw transcripts, standalone artifacts, and project documents stay local. If your vault contains only transcripts, extract notes first or explicitly include raw material with `--include-raw-conversations`.

**Creating a bundle uploads nothing.** Homebrew installs already include [penfield-import](https://github.com/penfieldlabs/penfield-import). With `pip` or `pipx`, add it via `python -m pip install 'penfield-liberate[penfield]'` or `pipx inject penfield-liberate penfield-import`, then sign in and preview the import:

```bash
penfield-liberate --login
penfield-liberate push penfield-bundle.zip --dry-run
```

When you're ready to upload, run `penfield-liberate push penfield-bundle.zip`. For API-key authentication, use `PENFIELD_API_KEY`, `--api-key-file`, or `--api-key-prompt`. For a bundle containing raw material, add `--include-raw-conversations` to both push commands.

## Learn more

Run `penfield-liberate --help` for all commands or `penfield-liberate export --help` for export options.

[Vault schema](docs/VAULT-SCHEMA.md) · [Architecture](docs/ARCHITECTURE.md) · [Security](SECURITY.md) · [Contributing](CONTRIBUTING.md) · [AGPL-3.0-or-later](LICENSE)
