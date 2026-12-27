# ADR-0005: Versioned extraction prompt

**Status:** Accepted

**Decision:** The LLM extraction prompt is a versioned file in the repo (`liberate/prompts/extract_v{N}.md`).

**Rationale:** Extraction quality depends almost entirely on the prompt. Versioning makes it iterable, testable, and A/B-comparable against a labeled set.
