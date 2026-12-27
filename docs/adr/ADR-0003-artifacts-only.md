# ADR-0003: Distilled Penfield bundle default & artifact backups for oversized notes

**Status:** Accepted

**Decision:** When explicitly bundling or pushing to Penfield, include distilled memories and native context items only by default (raw transcripts, standalone source artifacts, and project docs stay in the local `vault/` unless `--include-raw-conversations` is explicitly passed). Store full-content backups for oversized notes (`> 10,000` chars) as Penfield artifacts (up to 1 MiB each); do not use a document-upload path.

**Rationale:** The local Markdown vault is the complete verbatim archive; Penfield receives durable distilled knowledge rather than raw chat logs. Using Penfield artifacts for oversized note backups avoids document tier/count limits and keeps one storage mechanism.

**Note:** "Penfield artifact" (this storage target) is distinct from a "Claude/ChatGPT artifact" (source content the user created in a chat). Never conflate them.
