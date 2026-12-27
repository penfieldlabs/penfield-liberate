# ADR-0006: Conservative entity resolution

**Status:** Accepted

**Decision:** Exact-name matching by default; fuzzy candidates written to a review file. Never auto-merge people.

**Rationale:** Over-resolution is fabrication. "Sofia" may be a city or a person; "Dave" and "David" may be two people. A hard rule learned from the prototype build: never merge people by shared first name. Ambiguity is preserved for human/interactive resolution.
