# ADR-0001: Standalone tool

**Status:** Accepted

**Decision:** Ship as a standalone tool, separate from the Penfield loader and the generic extraction engine.

**Rationale:** Conversation-archive extraction is a distinct job with a clear identity ("get off ChatGPT/Claude, keep your knowledge"). It produces the same vault format the loader already consumes, so ecosystem interop is preserved while scope stays clean.
