# ADR-0011: Artifact detection across mechanisms

**Status:** Accepted

**Decision:** Detect source artifacts via a known set of content-producing tools plus a payload heuristic; do not hardcode one tool name.

**Rationale:** Validated against real exports, Claude artifacts have no single mechanism — they depend on the user's enabled tools/MCP:
- computer-use: `create_file` + ordered `str_replace` (reconstruct by filesystem replay per path)
- widget/MCP: e.g. a widget tool carrying a code payload
- classic panel (older accounts): an `artifacts` tool block with title/content

The robust strategy is a known-tool set plus a fallback: any tool call whose input carries a substantial code/text payload is a candidate artifact. ChatGPT embedded artifacts (code/canvas) are handled analogously.

ChatGPT Canvas (`canmore.create_textdoc` / `canmore.update_textdoc`) recovery is **best-effort**: valid updates replay in sequence and valid no-match patterns remain clean no-ops, while malformed, truncated, oversized, or unresolved updates preserve the last recoverable version untouched (never guessing missing text), mark identifiable affected artifacts incomplete, and record explicit zero-PII warnings in `meta/drift_report.json` and CLI stderr output.
