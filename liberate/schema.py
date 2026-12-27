"""Canonical vocabulary, Penfield frontmatter contracts, and deterministic slugging.

Zero third-party dependencies (stdlib only) so archive/export/verify/bundle stay pyyaml-only.
"""

from __future__ import annotations

import re
import unicodedata

# Exact 24 relationship types shared by Penfield and obsidian-wikilink-types.
VALID_REL_TYPES: frozenset[str] = frozenset(
    {
        "supersedes",
        "updates",
        "evolution_of",
        "supports",
        "contradicts",
        "disputes",
        "parent_of",
        "child_of",
        "sibling_of",
        "composed_of",
        "part_of",
        "causes",
        "influenced_by",
        "prerequisite_for",
        "implements",
        "documents",
        "tests",
        "example_of",
        "responds_to",
        "references",
        "inspired_by",
        "follows",
        "precedes",
        "depends_on",
    }
)

# Exact writable Penfield memory_type values (never identity_core, personality_trait, checkpoint).
PENFIELD_WRITABLE_TYPES: frozenset[str] = frozenset(
    {
        "fact",
        "insight",
        "conversation",
        "correction",
        "reference",
        "task",
        "strategy",
        "relationship",
    }
)

PENFIELD_PROTECTED_TYPES: frozenset[str] = frozenset(
    {
        "identity_core",
        "personality_trait",
        "checkpoint",
    }
)

# Canonical Ore vs Gold classification (Ore stays in local Obsidian vault; Gold enters Penfield).
ORE_NOTE_TYPES: frozenset[str] = frozenset(
    {
        "conversation",
        "design_chat",
        "group_chat",
        "artifact",
        "project_doc",
    }
)
TIER0_GOLD_NOTE_TYPES: frozenset[str] = frozenset(
    {
        "native_memory",
        "custom_instructions",
        "project",
    }
)
EXTRACTED_GOLD_NOTE_TYPES: frozenset[str] = frozenset(
    {
        "decision",
        "fact",
        "insight",
        "correction",
        "preference",
        "strategy",
        "task",
        "entity",
        "relationship",
        "reference",
    }
)

# Richer Obsidian/human note_type -> valid writable Penfield memory_type.
NOTE_TYPE_TO_PENFIELD_TYPE: dict[str, str] = {
    "conversation": "conversation",
    "design_chat": "conversation",
    "group_chat": "conversation",
    "custom_instructions": "strategy",
    "native_memory": "fact",
    "project": "strategy",
    "project_doc": "reference",
    "artifact": "reference",
    "decision": "conversation",
    "fact": "fact",
    "insight": "insight",
    "correction": "correction",
    "preference": "fact",
    "strategy": "strategy",
    "task": "task",
    "entity": "reference",
    "relationship": "relationship",
    "reference": "reference",
    "index": "reference",
    "report": "reference",
}

MAX_TAGS = 10
MAX_TAG_LEN = 50
MAX_MEMORY_CHARS = 10_000
TRUNCATE_TARGET = 9_500
MAX_ARTIFACT_BYTES = 1 * 1024 * 1024  # 1 MiB, matches Penfield API enforcement

_WINDOWS_RESERVED: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)

_SLUG_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_TAG_BAD_RE = re.compile(r"[^a-z0-9-]")
_MULTI_DASH_RE = re.compile(r"-{2,}")
_ARTIFACT_PATH_RE = re.compile(r"^/[a-zA-Z0-9\-_./]+\Z")


def penfield_type_for(note_type: str | None, fallback: str = "reference") -> str:
    """Map any note_type or raw type string to a valid writable Penfield memory_type."""
    if not note_type:
        return fallback
    key = note_type.strip().lower()
    if key in NOTE_TYPE_TO_PENFIELD_TYPE:
        return NOTE_TYPE_TO_PENFIELD_TYPE[key]
    if key in PENFIELD_WRITABLE_TYPES:
        return key
    if key in PENFIELD_PROTECTED_TYPES:
        return "reference" if key == "checkpoint" else "fact"
    return fallback


def normalize_tag(tag: str) -> str:
    """Normalize a tag to Penfield's allowed format (1-50 lowercase alphanumeric/hyphen chars)."""
    raw = str(tag).strip().lower().replace(" ", "-").replace("_", "-")
    cleaned = _TAG_BAD_RE.sub("", raw)
    cleaned = _MULTI_DASH_RE.sub("-", cleaned).strip("-")
    if len(cleaned) > MAX_TAG_LEN:
        cleaned = cleaned[:MAX_TAG_LEN].rstrip("-")
    return cleaned


def normalize_tags(tags: list[str] | tuple[str, ...], *, prefix: str = "") -> list[str]:
    """Normalize, deduplicate (order-preserving), and cap tags at Penfield's 10-tag limit."""
    out: list[str] = []
    seen: set[str] = set()
    for raw in tags:
        candidate = f"{prefix}{raw}" if prefix else str(raw)
        norm = normalize_tag(candidate)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        out.append(norm)
        if len(out) >= MAX_TAGS:
            break
    return out


def slugify(name: str, *, max_len: int = 80, max_bytes: int = 100) -> str:
    """Convert a display title into a safe, human-readable, cross-platform filename slug.

    Preserves Unicode letters and digits (Japanese, Chinese, Cyrillic, Arabic, Latin, etc.)
    while stripping filesystem-unsafe punctuation, trailing dots/spaces, bounding both char
    length and UTF-8 byte length (protecting Windows MAX_PATH), and guarding Windows reserved
    device names (CON, PRN, AUX, NUL, COM1-COM9, LPT1-LPT9).
    """
    if not isinstance(name, str):
        name = str(name)
    normalized = unicodedata.normalize("NFC", name).replace("\x00", "")
    parts: list[str] = []
    prev_dash = True
    for ch in normalized:
        cat = unicodedata.category(ch)
        if cat and cat[0] in ("L", "N"):
            parts.append(ch.lower())
            prev_dash = False
        elif not prev_dash:
            parts.append("-")
            prev_dash = True
    slug = "".join(parts).strip("- .")

    if len(slug) > max_len:
        truncated = slug[:max_len]
        last_hyphen = truncated.rfind("-")
        if last_hyphen > max_len // 2:
            truncated = truncated[:last_hyphen]
        slug = truncated.strip("- .")

    if len(slug.encode("utf-8")) > max_bytes:
        out_chars: list[str] = []
        used = 0
        for ch in slug:
            cb = len(ch.encode("utf-8"))
            if used + cb > max_bytes:
                break
            out_chars.append(ch)
            used += cb
        slug = "".join(out_chars).strip("- .")

    if not slug:
        return "_unnamed"

    first_segment = slug.split(".", 1)[0].split("-", 1)[0].rstrip(" ").upper()
    if first_segment in _WINDOWS_RESERVED:
        slug = f"_{slug}"
    return slug.rstrip(". ")


def validate_path(name: str) -> bool:
    """Return True if *name* passes path-safety checks (matching penfield_import.py)."""
    if "\x00" in name or ":" in name or "\n" in name or "\r" in name:
        return False
    if len(name.encode("utf-8")) > 1024:
        return False
    normalized = name.replace("\\", "/")
    for segment in (s for s in normalized.split("/") if s):
        if segment == "..":
            return False
        base = segment.split(".")[0].rstrip(" ").upper()
        if base in _WINDOWS_RESERVED:
            return False
    return True


def is_valid_artifact_path(path: str) -> bool:
    """Validate a Penfield artifact path (leading '/', safe chars, safe segments)."""
    return bool(_ARTIFACT_PATH_RE.match(path)) and validate_path(path.lstrip("/"))


def sanitize_wikilink_alias(title: str, fallback: str = "") -> str:
    """Make *title* safe inside ``[[slug|Title @rel_type]]`` (no backticks or spurious @tokens)."""
    cleaned = re.sub(r"[\[\]|#`\r\n]+", " ", title or "").strip()
    # Prevent accidental extra @type tokens inside alias text (/(?:^|\s)@([\w-]+)/).
    cleaned = re.sub(r"(?:^|\s)@(?=[\w-])", lambda m: m.group(0).replace("@", "at "), cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned[:120] or fallback


def markdown_code_fence(content: str, lang: str = "") -> str:
    """Wrap *content* in a dynamic backtick fence longer than any backtick run inside *content*."""
    runs = re.findall(r"`+", content or "")
    fence_len = max((len(r) for r in runs), default=2) + 1
    fence_len = max(3, fence_len)
    fence = "`" * fence_len
    safe_lang = re.sub(r"[^A-Za-z0-9_+-]", "", lang or "")
    return f"{fence}{safe_lang}\n{content}\n{fence}"


class SlugRegistry:
    """Deterministic, collision-free vault-wide slug allocator keyed by stable node id."""

    def __init__(
        self,
        existing_id_to_slug: dict[str, str] | None = None,
        existing_slugs: set[str] | None = None,
    ) -> None:
        self._id_to_slug: dict[str, str] = dict(existing_id_to_slug or {})
        self._used: set[str] = {s.casefold() for s in (existing_slugs or set())} | {
            s.casefold() for s in self._id_to_slug.values()
        }

    def allocate(self, node_id: str, title: str, *, fallback: str = "note") -> str:
        """Return the existing slug for ``node_id`` or allocate a unique human-readable one."""
        if node_id in self._id_to_slug:
            return self._id_to_slug[node_id]
        base = slugify(title)
        if base == "_unnamed" and fallback:
            base = slugify(fallback)
        slug = base
        if slug.casefold() in self._used:
            n = 2
            while True:
                suffix = f"-{n}"
                cand_base = base
                while len(f"{cand_base}{suffix}".encode()) > 100 and len(cand_base) > 1:
                    cand_base = cand_base[:-1].rstrip("- .")
                cand = f"{cand_base}{suffix}"
                if cand.casefold() not in self._used:
                    slug = cand
                    break
                n += 1
        self._used.add(slug.casefold())
        self._id_to_slug[node_id] = slug
        return slug

    def get(self, node_id: str) -> str | None:
        return self._id_to_slug.get(node_id)

    def all_mappings(self) -> dict[str, str]:
        return dict(self._id_to_slug)
