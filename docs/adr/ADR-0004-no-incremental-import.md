# ADR-0004: No incremental import or repeat merges

**Status:** Accepted

**Decision:** Export each archive into a fresh output directory; no incremental sync, repeat imports, or historical merges into occupied/completed destinations.

**Rationale:** This is liberation, not sync — help people leave, not straddle. Exact-job resume (`meta/job.json`) handles interrupted runs without modifying user edits; completed or occupied destinations are refused cleanly so user files are never clobbered. Incremental merging adds conflict complexity for a use case we intentionally exclude.
