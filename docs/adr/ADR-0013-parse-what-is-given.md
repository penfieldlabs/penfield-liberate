# ADR-0013: Parse what the export gives us

**Status:** Accepted

**Decision:** Support the formats as the platforms actually emit them; degrade gracefully and log drift rather than trying to normalize away platform inconsistencies.

**Rationale:** Both export formats are undocumented and change without notice. Fingerprint detection, graceful handling of unknown fields, and explicit drift logging keep the tool robust. We don't try to fix the platforms' format choices.
