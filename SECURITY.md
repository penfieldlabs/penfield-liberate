# Security Policy

## Reporting a Vulnerability

Please report security issues privately to the Penfield team rather than opening a public GitHub issue with exploit details or private user data.

## Threat Model & Built-In Defenses

- **Offline-first core:** `inspect`, `export`, `verify`, `consolidate`, and `bundle` perform zero network calls and require only `PyYAML`.
- **Safe API key input:** `--api-key` is rejected immediately without echoing the secret (command-line flags leak into `ps` output and shell history). Provide Penfield API keys via:
  - `PENFIELD_API_KEY` environment variable,
  - `--api-key-file <path>` (refuses symlinks via `O_NOFOLLOW` + `fstat`, refuses non-regular files, and refuses group- or world-readable permissions `st_mode & 0o077 != 0` on POSIX), or
  - `--api-key-prompt` (uses `getpass`, strictly refuses non-TTY execution).
  - **Windows note:** POSIX mode bits (`0600` / `0700`) are not enforced by Windows NTFS ACLs. On Windows, store API key files and exported vaults inside your user profile directory and restrict ACLs explicitly (for example with `icacls <path> /inheritance:r /grant:r "%USERNAME%:(R)"`).
- **Local privacy defaults:**
  - Newly created output, vault, metadata, and staging directories use mode `0700` on POSIX; `meta/media_manifest.json` and Penfield ZIP bundles use mode `0600` on POSIX.
  - Records marked `do_not_remember` (and any ambiguous/conflicting flags) are excluded fail-closed, including their media filenames and derived context.
  - Shared conversations are excluded by default; an unreadable or malformed `shared_conversations.json` halts the run fail-closed (even with `--allow-partial`) unless `--include-shared` is explicitly passed.
  - Remote Markdown/HTML image embeds in imported prose are converted to plain links by default (`--allow-remote-images` opts out) so viewing notes in Obsidian does not trigger remote network fetches.
- **Untrusted chat content isolation:**
  - `claude-cli` extraction probes and requires `--tools ""`, `--strict-mcp-config`, `--setting-sources ""`, `--disable-slash-commands`, and `--no-session-persistence`, executing inside an empty temporary working directory.
  - Symlinks inside the resolved output root, archive inputs, bundle targets, and checkpoint directories are rejected.
  - `meta/drift_report.json` records schema structure only — never user message content or personal filenames.
