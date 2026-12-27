"""Parser interface + normalized intermediate representation.

This is the CONTRACT between parsers and the rest of the pipeline (see
docs/ARCHITECTURE.md). Everything downstream — triage, extract, vault, ingest —
consumes NormalizedConversation and never touches raw export shapes. This module holds the
schema and the abstract interface only — no parsing logic lives here.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class NormalizedMessage:
    role: str  # "user" | "assistant" | "system" | "tool"
    content: str  # plain text, cleaned
    timestamp: str | None = None  # ISO 8601 (UTC)
    model: str | None = None  # ChatGPT only; Claude has no model field
    is_reasoning: bool = False  # ChatGPT thoughts/reasoning_recap; Claude thinking blocks


@dataclass
class EmbeddedArtifact:
    """A user-facing artifact reconstructed from the source.

    Source artifacts have no single mechanism (see ADR-0011): they may come from
    create_file + str_replace replay, a widget tool payload, or a classic artifacts
    block. `tool` records which mechanism produced it; `content` is the final
    reconstructed text. Distinct from a Penfield artifact (storage target, ADR-0003).
    """

    title: str
    content: str
    source_message_index: int
    tool: str | None = None  # producing mechanism, e.g. "create_file", "visualize:show_widget"
    media_type: str | None = None  # file extension / mime
    incomplete: bool = False  # True when one or more replay updates were skipped/truncated
    skipped_updates: int = 0  # count of skipped/rejected replay updates on this artifact


@dataclass
class AttachmentRef:
    filename: str
    file_type: str | None = None
    extracted_text: str | None = None
    original_path: str | None = None  # path in ZIP (manifest only, not imported)
    source_message_index: int | None = None


@dataclass
class AlternateBranch:
    """An off-main conversational branch (edited/regenerated turns, excluding tool/system nodes)."""

    messages: list[NormalizedMessage] = field(default_factory=list)
    branch_index: int = 1


@dataclass
class NormalizedConversation:
    id: str
    source: str  # "chatgpt" | "claude"
    title: str
    created_at: str  # ISO 8601 (UTC)
    updated_at: str
    # kind lets parsers return non-conversation items in the same list (the briefing
    # allows "special NormalizedConversation entries"). The vault writer routes by kind.
    kind: str = (
        "conversation"  # conversation | custom_instructions | native_memory | project | project_doc
    )
    messages: list[NormalizedMessage] = field(default_factory=list)
    model: str | None = None  # primary model (ChatGPT); None for Claude
    message_count: int = 0  # number of messages (not user+assistant turn pairs)
    user_word_count: int = 0
    assistant_word_count: int = 0
    summary: str | None = None  # Claude's pre-computed summary (preserve)
    artifacts: list[EmbeddedArtifact] = field(default_factory=list)
    attachments: list[AttachmentRef] = field(default_factory=list)
    alternate_branches: list[AlternateBranch] = field(default_factory=list)
    omitted_branch_endpoints: int = 0
    omitted_branch_messages: int = 0
    # Source-specific signals surfaced for triage/privacy:
    do_not_remember: bool = False  # honored by default (ADR-0012)
    is_group_chat: bool = False  # ChatGPT group chats / Claude Teams group chats
    extraction_prompt_version: str | None = None  # reproducibility (ADR-0005)
    metadata: dict = field(default_factory=dict)  # source_file, parse_warnings, signals, etc.


class BaseParser(ABC):
    """Every source format implements detect() + parse(); see docs/ARCHITECTURE.md.

    Adding a new format = one new module implementing this interface + a registry
    entry + a CLI flag. No downstream changes.
    """

    source: str = ""  # subclasses set "chatgpt" | "claude" | ...
    duplicates_dropped: int = 0

    @staticmethod
    @abstractmethod
    def detect(zip_path: Path) -> bool:
        """Return True if this ZIP matches this parser's format."""
        raise NotImplementedError

    @abstractmethod
    def parse(self, zip_path: Path) -> list[NormalizedConversation]:
        """Parse the ZIP into normalized conversations."""
        raise NotImplementedError


def parse_dnr_flag(obj: object) -> tuple[bool, bool]:
    """Parse ``do_not_remember`` / ``is_do_not_remember`` fail-closed.

    Returns ``(is_dnr, is_ambiguous)``. Any non-boolean non-null value (e.g. ``[]``,
    ``"true"``, ``{}``) or conflicting booleans across both keys fails closed as
    ``(True, True)`` so ambiguous exclusion flags are never retained by default.
    """
    if not isinstance(obj, dict):
        return False, False
    found: list[bool] = []
    for key in ("do_not_remember", "is_do_not_remember"):
        if key not in obj:
            continue
        val = obj[key]
        if val is None:
            continue
        if isinstance(val, bool):
            found.append(val)
        else:
            return True, True
    if not found:
        return False, False
    if len(set(found)) > 1:
        return True, True
    return found[0], False


def apply_conflicting_dnr_exclusions(conversations: list[NormalizedConversation]) -> int:
    """Fail closed when duplicate ``(source, id)`` records disagree on ``do_not_remember``.

    Marks all copies of conflicting IDs as ``do_not_remember=True`` and sets
    ``metadata["ambiguous_dnr"] = True`` so unflagged duplicates never leak.
    Returns the number of conflicting records flagged.
    """
    dnr_by_src_id: dict[tuple[str, str], set[bool]] = {}
    for c in conversations:
        dnr_by_src_id.setdefault((c.source, c.id), set()).add(bool(c.do_not_remember))
    conflicting = {k for k, flags in dnr_by_src_id.items() if len(flags) > 1}
    if not conflicting:
        return 0
    flagged = 0
    for c in conversations:
        if (c.source, c.id) in conflicting:
            c.do_not_remember = True
            if isinstance(c.metadata, dict):
                c.metadata["ambiguous_dnr"] = True
            flagged += 1
    return flagged


def deduplicate_cross_shard_conversations(
    conversations: list[NormalizedConversation],
) -> tuple[list[NormalizedConversation], int]:
    """Deduplicate conversations sharing ``(source, id)`` across different source files.

    Selection rule (deterministic):
    1. Keep the copy with the newest ``updated_at`` (fallback ``created_at``).
    2. On a tie or missing timestamps, keep the copy with more messages.
    3. On an exact tie, preserve the earlier copy in input order.

    Same-file duplicate IDs (e.g., an export file literally containing two records with the
    same ID) are preserved so ``stable_id`` disambiguation (`id#2`) continues to work.
    Always call :func:`apply_conflicting_dnr_exclusions` BEFORE calling this function.
    """
    from ..util import normalize_iso

    def _rank(conv: NormalizedConversation) -> tuple[str, int, int]:
        ts = normalize_iso(conv.updated_at) or normalize_iso(conv.created_at) or ""
        return (ts, int(conv.message_count or 0), len(conv.messages))

    # Map (source, id) -> index of best copy per distinct source_file
    groups: dict[tuple[str, str], list[tuple[int, str, NormalizedConversation]]] = {}
    for idx, conv in enumerate(conversations):
        if conv.kind != "conversation" or conv.id.startswith(
            ("parse-error::", "record-parse-error::")
        ):
            continue
        src_file = str(conv.metadata.get("source_file") or "")
        groups.setdefault((conv.source, conv.id), []).append((idx, src_file, conv))

    drop_indices: set[int] = set()
    for entries in groups.values():
        distinct_files = {sf for _, sf, _ in entries}
        if len(distinct_files) <= 1:
            continue
        # Pick the single winning copy across files: highest rank, tie-break earliest index
        best_idx = entries[0][0]
        best_rank = _rank(entries[0][2])
        for idx, _sf, conv in entries[1:]:
            r = _rank(conv)
            if r > best_rank:
                best_rank = r
                best_idx = idx
        best_file = next(sf for idx, sf, _ in entries if idx == best_idx)
        for idx, sf, _ in entries:
            if sf != best_file:
                drop_indices.add(idx)

    if not drop_indices:
        return conversations, 0
    kept = [c for i, c in enumerate(conversations) if i not in drop_indices]
    return kept, len(drop_indices)
