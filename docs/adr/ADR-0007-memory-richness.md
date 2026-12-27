# ADR-0007: Memory richness over brevity

**Status:** Accepted

**Decision:** Extraction targets rich, contextual, self-contained memories, not atomic factoids.

**Rationale:** An earlier hand-built run produced memories that were accurate but thin (~300-500 chars), losing the reasoning that made them useful. With ~10K chars available, each memory should answer "why", not just "what", and stand alone without the raw conversation.
