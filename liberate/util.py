"""Small shared helpers (stdlib only — zero-LLM core stays pyyaml-only)."""

from __future__ import annotations

import errno
import os
import re
import stat
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def epoch_to_iso(ts: float | int | None) -> str | None:
    """Unix epoch seconds (float/int) -> ISO 8601 UTC string. None/0 -> None."""
    if not ts or isinstance(ts, bool):
        return None
    try:
        return datetime.fromtimestamp(float(ts), tz=timezone.utc).isoformat().replace("+00:00", "Z")
    except (ValueError, TypeError, OSError, OverflowError):
        return None


def normalize_iso(ts: object) -> str | None:
    """Best-effort normalize an ISO 8601 string to ...Z form. Non-strings -> None."""
    if not isinstance(ts, str) or not ts.strip():
        return None
    s = ts.strip()
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    except ValueError:
        return s


# Chinese / Japanese characters (Han ideographs, Hiragana, Katakana) — excludes Korean Hangul.
_CJ_CHAR_RE = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002ebef"
    r"\u3040-\u309f\u30a0-\u30ff\u31f0-\u31ff\uff66-\uff9f]"
)

# Korean Hangul syllables (weight 2 in effective_content_length; space-delimited in count_words).
_HANGUL_SYLLABLE_RE = re.compile(r"[\uac00-\ud7a3]")

# Non-space-delimited scripts: Chinese/Japanese plus Thai, Lao, Khmer, and Burmese/Myanmar.
_NON_SPACE_SCRIPT_RE = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002ebef"
    r"\u3040-\u309f\u30a0-\u30ff\u31f0-\u31ff\uff66-\uff9f"
    r"\u0e00-\u0e7f\u0e80-\u0eff\u1780-\u17ff\u1000-\u109f\uaa60-\uaa7f]"
)

# CJK / fullwidth punctuation (stripped to spaces only when non-space scripts are present so
# standalone CJK periods/commas do not inflate space-delimited token counts).
_CJK_PUNCT_RE = re.compile(r"[\u3000-\u303f\uff01-\uff0f\uff1a-\uff20\uff3b-\uff40\uff5b-\uff65]")


def count_words(text: str | None) -> int:
    """Script-aware word count.

    Space-delimited scripts (English, Korean Hangul, European languages, etc.) are counted
    strictly on whitespace. Non-space-delimited scripts (Chinese, Japanese, Thai, Lao, Khmer,
    Burmese/Myanmar) are replaced with spaces before splitting so mixed text is never
    double-counted, and contribute ``ceil(chars / 2)`` words.
    """
    if not text or not isinstance(text, str):
        return 0
    if text.isascii():
        return len(text.split())
    stripped, non_space_chars = _NON_SPACE_SCRIPT_RE.subn(" ", text)
    if non_space_chars == 0:
        return len(text.split())
    stripped = _CJK_PUNCT_RE.sub(" ", stripped)
    return len(stripped.split()) + (non_space_chars + 1) // 2


def effective_content_length(text: str | None) -> int:
    """Return content length weighting Chinese/Japanese chars as 3 and Hangul syllables as 2.

    English and all other characters have weight 1 (unchanged).
    """
    if not text or not isinstance(text, str):
        return 0
    if text.isascii():
        return len(text)
    cj_count = len(_CJ_CHAR_RE.findall(text))
    hangul_count = len(_HANGUL_SYLLABLE_RE.findall(text))
    return len(text) + 2 * cj_count + hangul_count


_SLUG_RE = re.compile(r"[^a-z0-9._-]+")


def safe_slug(value: str, fallback: str = "untitled") -> str:
    """Filesystem-safe slug for filenames (collisions are handled by the caller)."""
    s = _SLUG_RE.sub("-", (value or "").strip().lower()).strip("-._")
    return s[:80] or fallback


def resolve_output_root(path: Path) -> Path:
    """Resolve a user-specified output root once so symlinked ancestors (e.g. macOS ``/tmp``)
    work cleanly while symlinks *inside* the resolved root are still strictly rejected."""
    return Path(path).expanduser().resolve()


def ensure_private_dir(path: Path, mode: int = 0o700) -> Path:
    """Create *path* (and any missing parent directories) with ``0700`` mode on POSIX.

    Pre-existing parent directories (such as ``/tmp`` or ``$HOME``) are never chmodded.
    """
    target = Path(path)
    missing: list[Path] = []
    cur = target
    while not cur.exists():
        missing.append(cur)
        if cur == cur.parent:
            break
        cur = cur.parent
    for d in reversed(missing):
        d.mkdir(mode=mode, exist_ok=True)
        if os.name == "posix":
            try:
                os.chmod(d, mode)
            except OSError:
                pass
    if not missing and not target.exists():
        target.mkdir(parents=True, exist_ok=True)
    return target


def reject_symlink_path(
    path: Path, *, check_all_ancestors: bool = True, stop_at: Path | None = None
) -> None:
    """Raise ``ValueError`` if *path* or any ancestor directory (up to *stop_at*) is a symlink."""
    if path.is_symlink():
        raise ValueError(f"Refusing to access symlink path: {path}")
    if not check_all_ancestors:
        return
    cur = path.parent
    while True:
        if stop_at is not None and cur == stop_at:
            break
        if cur.is_symlink():
            raise ValueError(f"Refusing to traverse symlinked directory: {cur}")
        if cur == cur.parent:
            break
        cur = cur.parent


def atomic_write_bytes(path: Path, data: bytes, *, mode: int | None = None) -> None:
    """Write *data* atomically using a unique ``mkstemp`` file (0600 upfront) + ``os.replace``.

    Rejects symlinked destination paths and symlinked ancestor directories.
    Creates missing parent directories with private ``0700`` permissions on POSIX.
    """
    target = Path(path)
    reject_symlink_path(target, check_all_ancestors=True)
    ensure_private_dir(target.parent)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        if mode is not None and os.name == "posix":
            os.chmod(tmp_path, mode)
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_text(path: Path, text: str, *, mode: int | None = None) -> None:
    """Write UTF-8 *text* atomically with explicit LF (``\\n``) newlines across all platforms."""
    target = Path(path)
    reject_symlink_path(target, check_all_ancestors=True)
    ensure_private_dir(target.parent)
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(normalized)
        if mode is not None and os.name == "posix":
            os.chmod(tmp_path, mode)
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


_MAX_API_KEY_FILE_BYTES = 4096


def read_api_key_file(path: Path | str) -> str:
    """Read an API key from a private regular file without following symlinks.

    - Refuses symlinks (``is_symlink()`` + ``O_NOFOLLOW`` on POSIX).
    - Refuses non-regular files (directories, FIFOs, device nodes).
    - Refuses group- or world-accessible files on POSIX (``st_mode & 0o077 != 0``).
    - Never includes file contents in any raised exception message.
    """
    p = Path(path).expanduser()
    if p.is_symlink():
        raise ValueError(f"Refusing symlinked API key file: {p}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(p), flags)
    except OSError as exc:
        if exc.errno in (errno.ELOOP, getattr(errno, "EMLINK", -1)):
            raise ValueError(f"Refusing symlinked API key file: {p}") from exc
        if exc.errno == errno.ENOENT:
            raise ValueError(f"API key file not found: {p}") from exc
        raise ValueError(
            f"Cannot open API key file {p}: {exc.strerror or type(exc).__name__}"
        ) from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"API key file must be a regular file: {p}")
        if os.name == "posix" and (st.st_mode & 0o077) != 0:
            raise ValueError(
                f"Refusing API key file {p} with unsafe permissions "
                f"({oct(stat.S_IMODE(st.st_mode))}); run 'chmod 600 {p}'."
            )
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            raw = fh.read(_MAX_API_KEY_FILE_BYTES + 1)
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
    if len(raw) > _MAX_API_KEY_FILE_BYTES:
        raise ValueError(
            f"API key file {p} is unexpectedly large (max {_MAX_API_KEY_FILE_BYTES} bytes)."
        )
    try:
        text = raw.decode("utf-8").strip()
    except UnicodeDecodeError as exc:
        raise ValueError(f"API key file {p} is not valid UTF-8 text.") from exc
    if not text:
        raise ValueError(f"API key file is empty: {p}")
    return text


_ERR_SECRET_RE = re.compile(
    r"(?:Bearer\s+[A-Za-z0-9._~+/=-]{8,}|"
    r"(?:sk[-_]|tm_pf_|ghp_|gho_|github_pat_)[A-Za-z0-9._=-]{8,}|"
    r"(https?://)([^:@/\s]+):([^@/\s]+)@)",
    re.IGNORECASE,
)


def sanitize_error_text(msg: str) -> str:
    """Mask bearer tokens, API keys, and URL userinfo in diagnostic/error messages."""

    def _repl(m: re.Match[str]) -> str:
        if m.group(1):
            return f"{m.group(1)}<redacted>@"
        return "<redacted>"

    return _ERR_SECRET_RE.sub(_repl, str(msg or ""))
