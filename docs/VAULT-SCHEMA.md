# Vault Schema Specification

`penfield-liberate` uses plain Markdown (`.md`) and YAML frontmatter as its **canonical
read+write intermediate representation** (Vault-as-IR). Every tool in the workflow —
`export`, `extract`, `--skill` agent enrichment, `verify --fix`, `consolidate`, `bundle`,
and `push` — operates directly on this open on-disk format with no proprietary database.

This format is jointly compatible with:
- Any plain-text editor, Git repo, or coding agent
- **Obsidian** and the [`obsidian-wikilink-types`](https://github.com/penfieldlabs/obsidian-wikilink-types) plugin
- **[Penfield](https://penfield.app)** via `penfield-import` (both vault import and `penfield-bundle.zip`)

---

## 1. Workspace Layout

By default, `penfield-liberate export <archive> -o ./liberated` writes ONE fresh local
Markdown vault (no model calls and no Penfield ZIP unless explicitly requested):

```text
liberated/
├── vault/                         # Canonical open Markdown + YAML vault (default output)
│   ├── INDEX.md                   # Vault overview & entry point
│   ├── GRAPH_REPORT.md            # Graph stats, hubs, relationship breakdown, health
│   ├── conversations/
│   │   ├── claude/                # Claude conversations & design chats
│   │   └── chatgpt/               # ChatGPT conversations & group chats
│   ├── projects/                  # Claude projects & project documents
│   ├── claude-memories/           # Claude native & project memories
│   ├── custom-instructions/       # ChatGPT custom instructions
│   ├── artifacts/                 # Reconstructed standalone artifacts
│   ├── extracted/                 # Distilled memories (extract or --skill mode)
│   │   ├── decisions/
│   │   ├── facts/
│   │   ├── insights/
│   │   ├── corrections/
│   │   ├── preferences/
│   │   ├── strategies/
│   │   └── tasks/
│   └── entities/                  # Entity profiles (extract or --skill mode)
├── meta/                          # Machine metadata (outside vault/ so vault stays pure .md)
│   ├── job.json                   # Destination ownership & interrupted-job resume state
│   ├── manifest.json
│   ├── stats.json
│   ├── triage.json
│   ├── merge_candidates.json      # (extract mode)
│   └── .extract-cache/            # Per-conversation SHA256 LLM cache
├── penfield-bundle.zip            # (explicit `bundle` or `--bundle` only; distilled 1.0.0 ZIP)
├── SKILL.md                       # (--skill mode) Self-contained Agent Skill
├── AGENTS.md                      # (--skill mode) Thin agent entrypoint pointer
└── staging/                       # (--skill mode) Pre-triaged batches + progress.json
    ├── batches/
    └── progress.json
```

---

## 2. Filenames & Slugs

- Every note filename is a human-readable, collision-free lowercase slug (`slugify()`):
  - Unicode NFKD normalized (accents stripped), NUL bytes removed, non-alphanumeric runs
    collapsed to `-`, capped at 100 chars on a hyphen boundary.
  - Windows reserved device names (`CON`, `PRN`, `AUX`, `NUL`, `COM1`–`COM9`, `LPT1`–`LPT9`)
    are prefixed with `_`.
  - Collisions across the entire vault append `-2`, `-3`, etc.
- Stable identity is stored in YAML frontmatter `id:`. Resuming an interrupted job preserves
  existing slugs and user edits; completed or occupied destinations are refused without
  modifying user files.

---

## 3. Frontmatter Contract (`penfield-import` Compatible)

Every Markdown note in `vault/` carries YAML frontmatter:

```yaml
---
id: "cc1"
type: conversation
note_type: conversation
title: "Build a file"
source: claude
created: "2026-01-01T10:00:00Z"
updated: "2026-01-01T10:05:00Z"
messages: 2
importance: 0.7
tags:
  - imported
  - claude
  - has-artifacts
---
```

### Required & Reserved Fields

| Field | Contract |
|-------|----------|
| `id` | Stable unique string identifier for merge, dedup, and bundle ID remapping. |
| `type` | **Must be one of Penfield's 8 writable memory types:** `fact`, `insight`, `conversation`, `correction`, `reference`, `task`, `strategy`, `relationship`. Never `decision`, `entity`, `project`, `identity_core`, `personality_trait`, or `checkpoint`. |
| `note_type` | Richer human/Obsidian classification: `conversation`, `design_chat`, `group_chat`, `custom_instructions`, `native_memory`, `project`, `project_doc`, `artifact`, `decision`, `fact`, `insight`, `correction`, `preference`, `strategy`, `task`, `entity`, `index`, `report`. |
| `title` | Human-readable display title. |
| `tags` | YAML list of **at most 10 tags**, each 1–50 normalized lowercase `[a-z0-9-]` chars. |
| `source_conversation` | Optional `"[[conversation-slug]]"` provenance pointer back to the raw conversation. |
| `project_uuid` | Optional Claude project UUID preserved for deterministic `part_of` linking. |

### `note_type` → Penfield `type` Mapping

| `note_type` | Penfield `type` |
|-------------|-----------------|
| `conversation`, `design_chat`, `group_chat`, `decision` | `conversation` |
| `fact`, `preference`, `native_memory` | `fact` |
| `insight` | `insight` |
| `correction` | `correction` |
| `strategy`, `project`, `custom_instructions` | `strategy` |
| `task` | `task` |
| `reference`, `project_doc`, `artifact`, `entity`, `index`, `report` | `reference` |

---

## 4. Dual-Write Relationship Contract (`obsidian-wikilink-types`)

Because `obsidian-wikilink-types` syncs inline `@type` wikilinks to YAML frontmatter on save
(and deletes any frontmatter relationship key absent from the body), every outgoing
relationship is **always written in both places from the same canonical edge map**:

1. **YAML frontmatter** (double-quoted wikilinks keyed by relationship type):
   ```yaml
   part_of:
     - "[[synthetic-project]]"
   ```
2. **Inline `## Relationships` section** (clean pure-Markdown trailing section, Unicode `→` arrow, alias with `@rel_type` — zero HTML comment clutter in Obsidian Live Preview):
   ```markdown
   ## Relationships

   - → [[synthetic-project|Synthetic Project @part_of]]
   ```
   `strip_relationships_section()` strips only generated `## Relationships` sections whose
   non-empty lines up to the next heading (or EOF) strictly match `- → [[slug|alias @type]]`
   bullets (plus backwards-compatible support for legacy `<!-- liberate:relationships:start/end -->`
   blocks), preserving user prose and fenced code blocks verbatim.

### Rules
- **Direction:** Outgoing edges are written only on the source note.
- **No self-loops:** `from_slug != to_slug`.
- **Standard 24-type vocabulary:**
  `supersedes`, `updates`, `evolution_of`, `supports`, `contradicts`, `disputes`,
  `parent_of`, `child_of`, `sibling_of`, `composed_of`, `part_of`, `causes`,
  `influenced_by`, `prerequisite_for`, `implements`, `documents`, `tests`, `example_of`,
  `responds_to`, `references`, `inspired_by`, `follows`, `precedes`, `depends_on`.
- **Deterministic zero-LLM structural links:**
  - `project_doc` `part_of` `project`
  - `design_chat` `part_of` `project`
  - `native_memory` (Claude `project_memories`) `part_of` `project`
  - `artifact` `documents` `conversation`

---

## 5. Penfield Bundle Contract (`penfield-bundle.zip` — Distilled Memories & Native Context by Default)

`penfield-liberate bundle <vault>` (or explicit `--bundle`) compiles distilled memories and
native context from any local vault into a Penfield `schema_version: "1.0.0"` ZIP archive
validated natively against `penfield-import v2.0.1`:

- **Included by default:** Native context (`native_memory`, `custom_instructions`,
  substantive `project`), distilled `extracted/` memories (`decision`, `fact`, `insight`,
  `correction`, `preference`, `strategy`, `task`, `relationship`, `reference`), and non-stub
  `entities/` profiles (`>= 1` learned fact).
- **Excluded by default:** raw transcripts (`conversation`, `design_chat`, `group_chat`),
  standalone raw `artifact` notes, `project_doc` dumps, `index`/`report` meta notes, parser
  error/drift stubs, empty entity stubs, and placeholder project stubs. Pass
  `--include-raw-conversations` to opt in to bundling raw material.
- `manifest.json` — `schema_version: "1.0.0"`, `source_tenant_id`, exact section `counts`.
- `memories.jsonl` — one JSON object per eligible note; 1–10,000 char content
  (smart-truncated at paragraph/heading boundaries if oversized), writable `memory_type`,
  `source_type: "api_import"`, `<= 10` normalized tags, and clean `source_conversation` slug
  metadata (wikilink brackets stripped).
- `relationships.jsonl` — deduplicated `DIRECTED` edges between bundled notes with
  `from_id != to_id`.
- `artifacts.jsonl` + `artifacts/liberate/...` — full UTF-8 backups (`<= 1 MiB`) for any
  oversized note (`> 10,000` chars), with exact `size_bytes` and `sha256`.
- `contexts.jsonl` & `documents.jsonl` — present (empty when unused).

---

## 6. Read + Write Verification & Destination Ownership

Run `penfield-liberate verify ./vault --fix --consolidate` at any time after hand-editing or
agent-enriching notes. Already-valid notes are never rewritten byte-for-byte; notes with
repairable issues preserve all custom YAML frontmatter keys, body prose, and non-generated
`## Relationships` headings verbatim. Occupied or completed export destinations are refused
without modifying user files; only the exact same interrupted job may resume in place.
