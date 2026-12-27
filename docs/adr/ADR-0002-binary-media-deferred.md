# ADR-0002: Binary media deferred

**Status:** Accepted

**Decision:** Binary files (images, PDFs, audio, video) are cataloged in a media manifest but not imported in v1.

**Rationale:** Multi-modal import is out of scope for liberation tooling. The manifest preserves the mapping (original names via the export's asset catalog) for a future `--include-media`.
