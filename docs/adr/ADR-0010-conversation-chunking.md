# ADR-0010: Conversation chunking for context windows

**Status:** Accepted

**Decision:** Conversations exceeding the extraction model's context window are chunked at natural boundaries with overlap, extracted per chunk, then consolidated.

**Rationale:** Refusing to extract long conversations loses value. Topic-boundary chunking with overlap preserves coherence; a consolidation pass resolves cross-chunk references.

**Implementation status:** *Partial.* The current implementation chunks by a fixed character window (~48k chars, ≈12k–24k tokens even on dense code/JSON/logs, with CJK-aware token bounding) with a 2k-char overlap and merges the per-chunk results — enough to avoid context-window overflow on 32k-context upstreams and the cheapest models. Token-accurate counting (`tiktoken`) and chunking at natural topic boundaries are the planned refinement; this ADR records the target.
