# Architecture

`penfield-liberate` extracts knowledge from ChatGPT and Claude conversation
exports into an open, portable vault of Markdown files (YAML frontmatter + typed
relationships), and optionally imports it into Penfield. This document is the
public design reference; decisions are recorded as ADRs in [`docs/adr/`](adr/).

## Pipeline

```
[ChatGPT ZIP]   [Claude ZIP]   [future formats]
       \             |              /
        parsers (one module per source format)
                     |
            NormalizedConversation[]   <- the contract (liberate/parsers/base.py)
                     |
            +--------+--------+
            |                 |
       Archive mode       Extract mode
       (no LLM)           (LLM distillation)
            |                 |
            +--------+--------+
                     |
                vault/ (Markdown + frontmatter)   <- always produced
                     |
            optional: --penfield import (API)
```

- **Archive mode** (default, no LLM): each conversation becomes one clean Markdown
  file. Fast, deterministic, zero cost. Proves the parsers and gives a searchable archive.
- **Extract mode** (LLM): reads whole conversations and distills durable knowledge
  (decisions, facts, insights, corrections, preferences, strategies, tasks, entities)
  into rich, self-contained memories with typed relationships. Per-conversation calls are
  independent, so they run concurrently (`--concurrency`) with `Retry-After`-aware
  backoff for provider rate limits — see [ADR-0016](adr/ADR-0016-extraction-concurrency.md).

The vault is always the primary deliverable; Penfield import is optional.

## Modular parsers

Every source format implements `BaseParser` (`detect()` + `parse()`) and returns
`NormalizedConversation[]`. Adding a format = one new module + a registry entry +
a CLI flag; nothing downstream changes. See `liberate/parsers/base.py` for the
normalized schema (the single contract between parsers and the rest of the pipeline).

Detection globs for each format's fingerprint:
- **ChatGPT**: `conversations-*.json` shards whose objects have a `mapping` (tree) key.
- **Claude**: `conversations.json` whose objects have `chat_messages` (array) key.

## Source format realities

Both export formats are undocumented and drift without notice. These notes are
validated against real exports; the parsers must handle them and log unknown
fields as drift rather than crash.

### ChatGPT
- **Sharded**: `conversations-000.json … -NNN.json`, no singular file. Merge all shards.
- **Tree**: walk `current_node` up via `parent`; reverse; skip null-message root.
  Branching is rare in practice but must be tolerated (follow the active branch).
- **Message fields** present: `author`, `content`, `create_time`, `id`, `metadata`.
  (No `status`/`recipient`/`weight`/`end_turn`.) Roles are `user`/`assistant` only.
- **content_type** dictates extraction (branch on it):
  - `text` → `parts[0]`
  - `multimodal_text` → string parts; dict parts are image/audio/video asset pointers (media manifest)
  - `thoughts` → no `parts`; read `thoughts[]{chunks,content,finished,summary}` (reasoning)
  - `reasoning_recap` → no `parts`; read `content` (string)
- **Privacy**: always honor `is_do_not_remember` / `do_not_remember` (fail closed on ambiguity). See [ADR-0012](adr/ADR-0012-honor-do-not-remember.md).
- **Aux files**: `user_settings.json` (custom instructions live in its `settings`),
  `message_feedback.json` (triage signal), `library_files.json` +
  `conversation_asset_file_names.json` (media catalog), `group_chats.json`,
  `shared_conversations.json`, `export_manifest.json`.

### Claude
- `conversations.json` with `chat_messages`. `content` is always a list of typed
  blocks; `text` is always present. Use `text` for the body; mine `content` blocks.
- **Block types**: `text`, `tool_use`, `tool_result`, `thinking` (reasoning — capture),
  `token_budget`, `flag`.
- **Branching** is exported via `parent_message_uuid` with no `current_node`; pick
  the canonical leaf (latest-timestamp leaf by default).
- **Artifacts have no single mechanism** — depends on the user's tools/MCP. Handle
  several plus a heuristic; see [ADR-0011](adr/ADR-0011-artifact-detection.md).
- `memories.json` is a single text blob (`conversations_memory`), not discrete items.
- `projects/` is a directory of per-UUID JSON (filter starter projects).
- `design_chats/` use a **different message schema** (`role` not `sender`, no top-level
  `text`, `content` is a dict with `content`/`contentBlocks`) and get a separate parse path.
- No `model` field anywhere. `attachments` (with extracted text) differ from `files`
  (binary refs).

## Vault output

Each file is Markdown with YAML frontmatter, a strict superset of OKF: `type` is
always present; typed relationships use the 24-type vocabulary (knowledge-evolution,
evidence, hierarchy, causation, implementation, conversation, sequence, dependency).
OKF consumers see valid OKF; Obsidian/Penfield consumers see typed wikilinks; any
tool sees clean Markdown.

## Penfield bundle & push (optional)

The local Obsidian vault keeps both raw verbatim history (`conversations/`, `artifacts/`,
`projects/` project docs) and distilled knowledge. Penfield output (`penfield-bundle.zip`
and `push`) includes **distilled memories and native context only by default**:

- **Included by default:** Native context (`native_memory`, `custom_instructions`, substantive
  `project`), distilled `extracted/` memories, and non-stub `entities/` profiles.
- **Excluded by default:** raw transcripts (`conversation`, `design_chat`, `group_chat`),
  raw standalone `artifact` notes, `project_doc`s, `INDEX.md`/`GRAPH_REPORT.md`, parser
  error/drift stubs, and empty entity/project stubs (pass `--include-raw-conversations` only
  if explicitly desired).

All uploads go through the unified deterministic Penfield `1.0.0` `penfield-bundle.zip`
format (`liberate/output/bundle.py` → `liberate/ingest/bridge.py`), which enforces
`penfield-liberate`'s distilled-only and DNR preflight and delegates OAuth device-code auth,
rate limiting, checkpointed ZIP upload, and readback verification directly to
`penfield-import` + `penfield_auth` (`v2.0.1`, optional `[penfield]` extra). Target a
different environment with `--dev` (`api-dev.penfield.app`), `--api-base URL`, or
`PENFIELD_API_BASE`.

## Design principles

1. The vault is the product; Penfield import is optional.
2. Distill, don't migrate.
3. Modular parsers — one file per format.
4. Resumable and production-grade (atomic writes, hashing, checkpoints, backoff).
5. Two-tier processing (Archive / Extract).
6. Parse what the export gives us; degrade gracefully and log drift. See [ADR-0013](adr/ADR-0013-parse-what-is-given.md).
