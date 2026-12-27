# ADR-0009: Streaming JSON for large exports

**Status:** Accepted

**Decision:** Use incremental/streaming JSON parsing for very large exports (configurable threshold); standard parsing below it.

**Rationale:** Power users may have exports exceeding 1 GB; loading everything into memory will crash constrained systems. ChatGPT's top-level array streams well. Adds an optional dependency only for the large-export path.

**Implementation status:** *Implemented.* `Archive.iter_json_array()` streams top-level JSON arrays record-by-record via `ijson` when the optional `[large]` extra (`pip install -e '.[large]'` or `pip install 'penfield-liberate[large] @ git+https://github.com/penfieldlabs/penfield-liberate.git@v0.1.0'`) is installed, with a graceful BOM-safe stdlib `json.load` fallback when absent. Both `ChatGPTParser`, `ClaudeParser`, and `fingerprint_archive` use streaming array iteration.
