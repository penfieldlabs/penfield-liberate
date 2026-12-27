"""Parser registry + auto-detection (see docs/ARCHITECTURE.md, Modular parsers)."""

from __future__ import annotations

from pathlib import Path

from .base import BaseParser, NormalizedConversation
from .chatgpt import ChatGPTParser
from .claude import ClaudeParser

PARSERS: list[type[BaseParser]] = [ChatGPTParser, ClaudeParser]

# CLI source-flag aliases -> parser
_BY_SOURCE: dict[str, type[BaseParser]] = {
    "chatgpt": ChatGPTParser,
    "claude": ClaudeParser,
    "claude-export": ClaudeParser,
}


def _instantiate(
    cls: type[BaseParser],
    *,
    include_thinking: bool = False,
    include_shared: bool = False,
    include_branches: bool = False,
) -> BaseParser:
    if cls is ClaudeParser:
        return ClaudeParser(include_thinking=include_thinking, include_branches=include_branches)
    if cls is ChatGPTParser:
        return ChatGPTParser(include_shared=include_shared, include_branches=include_branches)
    return cls()


def get_parser(
    source: str,
    *,
    include_thinking: bool = False,
    include_shared: bool = False,
    include_branches: bool = False,
) -> BaseParser:
    cls = _BY_SOURCE.get(source)
    if cls is None:
        raise ValueError(f"Unknown source {source!r}. Use one of: {sorted(_BY_SOURCE)}")
    return _instantiate(
        cls,
        include_thinking=include_thinking,
        include_shared=include_shared,
        include_branches=include_branches,
    )


def detect_parser(
    zip_path: Path,
    *,
    include_thinking: bool = False,
    include_shared: bool = False,
    include_branches: bool = False,
) -> BaseParser:
    matches = [cls for cls in PARSERS if cls.detect(zip_path)]
    if not matches:
        raise ValueError(
            f"No parser recognized this export: {zip_path}. "
            "Specify --chatgpt or --claude-export explicitly."
        )
    if len(matches) > 1:
        names = ", ".join(c.source for c in matches)
        raise ValueError(
            f"Multiple parsers matched ({names}). Specify --chatgpt or --claude-export."
        )
    return _instantiate(
        matches[0],
        include_thinking=include_thinking,
        include_shared=include_shared,
        include_branches=include_branches,
    )


def detect_source(zip_path: Path) -> str | None:
    """Return the matched parser source name (``'claude'`` / ``'chatgpt'``) or ``None``."""
    try:
        return detect_parser(Path(zip_path)).source
    except ValueError:
        return None


def detect_and_parse_with_meta(
    zip_path: Path,
    source: str | None = None,
    *,
    include_thinking: bool = False,
    include_shared: bool = False,
    include_branches: bool = False,
) -> tuple[list[NormalizedConversation], str, int]:
    """Parse *zip_path* returning ``(conversations, source_name, duplicates_dropped)``."""
    parser = (
        get_parser(
            source,
            include_thinking=include_thinking,
            include_shared=include_shared,
            include_branches=include_branches,
        )
        if source
        else detect_parser(
            zip_path,
            include_thinking=include_thinking,
            include_shared=include_shared,
            include_branches=include_branches,
        )
    )
    convs = parser.parse(Path(zip_path))
    return convs, parser.source, int(getattr(parser, "duplicates_dropped", 0) or 0)


def detect_and_parse_with_source(
    zip_path: Path,
    source: str | None = None,
    *,
    include_thinking: bool = False,
    include_shared: bool = False,
    include_branches: bool = False,
) -> tuple[list[NormalizedConversation], str]:
    """Parse *zip_path* and also return the canonical parser source name even on 0 records."""
    convs, src, _ = detect_and_parse_with_meta(
        zip_path,
        source,
        include_thinking=include_thinking,
        include_shared=include_shared,
        include_branches=include_branches,
    )
    return convs, src


def detect_and_parse(
    zip_path: Path,
    source: str | None = None,
    *,
    include_thinking: bool = False,
    include_shared: bool = False,
    include_branches: bool = False,
) -> list[NormalizedConversation]:
    convs, _ = detect_and_parse_with_source(
        zip_path,
        source,
        include_thinking=include_thinking,
        include_shared=include_shared,
        include_branches=include_branches,
    )
    return convs
