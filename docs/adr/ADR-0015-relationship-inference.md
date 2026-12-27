# ADR-0015: Relationship inference and graph emission

**Status:** Accepted

**Decision:** Build the knowledge graph from two conservative sources, represent it with
stable ids, and emit it to both the vault and Penfield (extract mode only):

1. **LLM-drawn item↔item edges.** The extraction model draws typed edges between the items
   it just extracted, referencing them by array position (`"decisions[0]"`, `"facts[1]"`)
   and choosing from the 24-type vocabulary. `parse_response` validates the type and maps
   the references to stable item ids; unknown types and dangling references are dropped.
2. **Deterministic item→entity `references` edges.** During consolidation, each item that
   mentions an entity by exact name (word-boundary match) gets a `references` edge to that
   entity profile. Entities become the cross-conversation hubs.

Every `ExtractedItem` and `EntityProfile` carries a **content-hash id**, so deduplication is
transparent (duplicates share an id) and edge endpoints stay valid. The vault writes each
node as `{id}.md` with typed `[[id]]` wikilinks in frontmatter (OKF + obsidian-wikilink-types).
On `--penfield`, the import creates a memory per node, maps ids → memory UUIDs, and
bulk-creates the relationships (`direction_type: DIRECTED`).

**Rationale:** Distilling instead of dumping is only worth it if the pieces connect — the
graph is the product. The LLM has the conversational context needed for semantic edges;
deterministic entity references are reliable and need no model. The bias is **sparse and
correct over dense and invented** (consistent with ADR-0006): validate types, drop
uncertain edges, never fabricate endpoints.

**Consequences:**
- **Extract mode** produces and imports the full graph (memories + entities + relationships).
- **Archive mode** has no relationships — it imports conversation-level memories only
  (there is nothing to relate).
- Relationship *quality* depends on the prompt; it is iterated as `prompts/extract_v{N}.md`
  (ADR-0005) and belongs in the extraction-quality benchmark.
