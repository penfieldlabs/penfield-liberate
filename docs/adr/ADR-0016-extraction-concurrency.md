# ADR-0016: Concurrent extraction with rate-limit-aware backoff

**Status:** Accepted

**Decision:** Run per-conversation LLM extraction concurrently (a worker pool sized by
`--concurrency`, default 4), and make every provider call resilient to rate limits with
`Retry-After`-aware exponential backoff + jitter.

**Context:** Extraction is one independent LLM call per conversation. Run sequentially, a
large archive (e.g. ~1,400 conversations at tens of seconds each) takes **many hours** —
unacceptable for the actual product, not just tests. The calls have no inter-dependencies,
so they parallelize cleanly; wall-clock drops to roughly `total / concurrency`.

**Rate limits (researched):**
- **OpenAI**: per-tier RPM/TPM (Free, Tier 1-5); `429` with `x-ratelimit-*` and `retry-after`
  headers; docs recommend exponential backoff with jitter.
- **OpenRouter**: paid models (incl. the default `deepseek/deepseek-chat`) have no hard rate
  limit; free (`:free`) models cap at ~20 req/min; `429`/`503` carry `Retry-After`, which is
  the authoritative delay.

**Implementation:**
- A worker pool (`extract_conversations`, `ThreadPoolExecutor`) — calls are I/O-bound, so
  threads suffice; results are returned in input order.
- The provider retry (`LLMProvider._retry`) catches only transient failures — `429`, `5xx`
  (incl. Cloudflare `529`), timeouts, and transport errors — and backs off honoring
  `Retry-After` first, else `2^n` capped at 60s, plus jitter. **Non-retryable 4xx (auth,
  validation) propagate immediately** — no pointless retries.
- Because retries absorb `429`s, the pool **self-throttles**: over-shooting a limit costs
  retries, not failures.

**Guidance (documented in README + `--concurrency` help):** default 4 is safe everywhere.
Raise it on higher OpenAI tiers or paid OpenRouter models; keep it low on Free tiers and
`:free` models.

**Consequences:** Large archives become practical (hours → ~1 tenth at concurrency 10).
The Penfield *import* side keeps its own sliding-window rate limiter (it's sequential and
write-heavy); this ADR concerns the *extraction* (read/LLM) side only.
