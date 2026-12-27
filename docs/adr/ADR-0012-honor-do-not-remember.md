# ADR-0012: Always honor do-not-remember exclusions

**Status:** Accepted

**Decision:** Records the user flagged `do_not_remember` / `is_do_not_remember` (and any ambiguous or conflicting exclusion flags) are always excluded before generating notes, prompts, batches, media manifests, or bundles. No override flag is exposed in v0.1.0.

**Rationale:** A tool processing someone's private archive must respect their explicit "don't remember" signal unconditionally and fail closed on ambiguity.
