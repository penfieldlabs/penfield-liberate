"""CJK-aware token/cost estimation and thread-safe hard budget caps.

Pure Python stdlib (zero third-party imports) so offline ``inspect`` and zero-LLM core
commands remain strictly PyYAML-only.
"""

from __future__ import annotations

import functools
import math
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PRICING_AS_OF = "2026-12"
DEFAULT_WORST_CASE_OUTPUT_TOKENS = 4096
_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

# CJK Unified Ideographs, Hiragana, Katakana, Hangul, CJK symbols & fullwidth forms.
_CJK_CHAR_RE = re.compile(
    r"[\u3000-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af\uff00-\uffef]"
)

# Published USD per 1M tokens (input, output) as of 2026-12 (estimate, not a billing guarantee).
_KNOWN_MODEL_RATES: dict[str, tuple[float, float]] = {
    "deepseek/deepseek-chat": (0.27, 1.10),
    "deepseek/deepseek-reasoner": (0.55, 2.19),
    "gpt-4o-mini": (0.15, 0.60),
    "openai/gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
    "openai/gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "openai/gpt-4.1-nano": (0.10, 0.40),
    "gpt-4o": (2.50, 10.00),
    "openai/gpt-4o": (2.50, 10.00),
    "gpt-4.1": (2.00, 8.00),
    "openai/gpt-4.1": (2.00, 8.00),
    "gpt-5-mini": (0.25, 2.00),
    "openai/gpt-5-mini": (0.25, 2.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-haiku-4-5-20251001": (1.00, 5.00),
    "anthropic/claude-haiku-4-5": (1.00, 5.00),
    "claude-sonnet-4-5": (3.00, 15.00),
    "anthropic/claude-sonnet-4-5": (3.00, 15.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "anthropic/claude-sonnet-4-6": (3.00, 15.00),
}

# Headline models shown in `penfield-liberate inspect` cost table.
HEADLINE_MODEL_PRICING: list[tuple[str, str, float, float]] = [
    ("openrouter", "deepseek/deepseek-chat", 0.27, 1.10),
    ("openai", "gpt-4o-mini", 0.15, 0.60),
    ("anthropic", "claude-haiku-4-5", 1.00, 5.00),
    ("ollama", "local (e.g. llama3.1)", 0.0, 0.0),
]


def estimate_token_float(text: str) -> float:
    """Unrounded CJK-aware token estimate (~1.5 tok/char for CJK, ~0.25 tok/char for Latin)."""
    if not text:
        return 0.0
    cjk_count = len(_CJK_CHAR_RE.findall(text))
    non_cjk = len(text) - cjk_count
    return cjk_count * 1.5 + non_cjk * 0.25


def estimate_tokens(text: str) -> int:
    """CJK-aware token estimate (~1.5 tok/char for CJK, ~0.25 tok/char for Latin/ASCII)."""
    if not text:
        return 0
    return max(1, math.ceil(estimate_token_float(text)))


@functools.lru_cache(maxsize=8)
def prompt_template_tokens(prompt_name: str = "extract_v1") -> int:
    """Measure the actual token count of a bundled prompt template on disk."""
    path = _PROMPTS_DIR / f"{prompt_name}.md"
    try:
        return estimate_tokens(path.read_text(encoding="utf-8"))
    except OSError:
        return 1800 if prompt_name.startswith("extract") else 650


def lookup_model_pricing(
    provider_name: str,
    model: str,
    *,
    is_local_loopback: bool = False,
) -> tuple[float, float] | None:
    """Return ``(input_usd_per_1m, output_usd_per_1m)`` or ``None`` if pricing is unknown.

    - ``claude-cli`` ALWAYS returns ``None`` (subscription/CLI billing is opaque).
    - ``ollama`` returns ``(0.0, 0.0)`` ONLY for local loopback hosts; remote hosts return ``None``.
    - Any unknown model returns ``None`` (NEVER ``(0.0, 0.0)``).
    """
    prov = (provider_name or "").strip().lower()
    if prov == "claude-cli":
        return None
    if prov == "ollama":
        return (0.0, 0.0) if is_local_loopback else None
    raw_model = (model or "").strip().lower()
    if not raw_model:
        return None
    # Direct match or provider-prefixed match
    if raw_model in _KNOWN_MODEL_RATES:
        return _KNOWN_MODEL_RATES[raw_model]
    if "/" in raw_model:
        bare = raw_model.split("/", 1)[1]
        if bare in _KNOWN_MODEL_RATES:
            return _KNOWN_MODEL_RATES[bare]
    prefixed = f"{prov}/{raw_model}"
    if prefixed in _KNOWN_MODEL_RATES:
        return _KNOWN_MODEL_RATES[prefixed]
    return None


def validate_budget_args(
    provider: Any,
    *,
    max_calls: int | None,
    max_cost: float | None,
) -> BudgetTracker | None:
    """Validate ``--max-calls`` and ``--max-cost`` before LLM calls; return tracker or None."""
    if max_calls is not None and (isinstance(max_calls, bool) or max_calls < 1):
        raise ValueError("--max-calls must be a positive integer (>= 1).")
    if max_cost is not None:
        if isinstance(max_cost, bool) or not math.isfinite(max_cost) or max_cost <= 0:
            raise ValueError("--max-cost must be a positive USD number (> 0).")
        prov_name = str(getattr(provider, "name", "") or "").strip().lower()
        model_name = str(getattr(provider, "model", "") or "").strip()
        if prov_name == "claude-cli":
            raise ValueError(
                "--max-cost is not supported for provider 'claude-cli' (CLI/subscription billing "
                "cannot be estimated reliably). Use --max-calls to cap CLI invocations instead."
            )
        is_local = prov_name == "ollama" and bool(
            getattr(provider, "is_local_loopback", lambda: False)()
        )
        rates = lookup_model_pricing(prov_name, model_name, is_local_loopback=is_local)
        if rates is None:
            raise ValueError(
                f"Pricing is unknown for {prov_name}/{model_name}; refusing --max-cost "
                "(unknown model pricing is never treated as $0). Use --max-calls instead."
            )
        in_rate, out_rate = rates
    else:
        in_rate, out_rate = None, None
        prov_name = str(getattr(provider, "name", "") or "").strip().lower()
        model_name = str(getattr(provider, "model", "") or "").strip()
        is_local = prov_name == "ollama" and bool(
            getattr(provider, "is_local_loopback", lambda: False)()
        )
        rates = lookup_model_pricing(prov_name, model_name, is_local_loopback=is_local)
        if rates is not None:
            in_rate, out_rate = rates

    if max_calls is None and max_cost is None:
        return None
    return BudgetTracker(
        max_calls=max_calls,
        max_cost_usd=max_cost,
        input_rate_per_1m=in_rate,
        output_rate_per_1m=out_rate,
    )


class BudgetExceededError(RuntimeError):
    """Raised before sending a request that would breach ``--max-calls`` or ``--max-cost``."""

    def __init__(
        self,
        kind: str,
        *,
        calls_used: int,
        max_calls: int | None,
        estimated_cost_usd: float,
        max_cost_usd: float | None,
        detail: str = "",
    ) -> None:
        self.kind = kind
        self.calls_used = calls_used
        self.max_calls = max_calls
        self.estimated_cost_usd = estimated_cost_usd
        self.max_cost_usd = max_cost_usd
        if kind == "calls":
            msg = f"Budget cap reached: --max-calls limit ({calls_used}/{max_calls} requests sent)."
        else:
            msg = (
                f"Budget cap reached: --max-cost limit (~${estimated_cost_usd:.4f} / "
                f"${max_cost_usd:.4f} est. USD cap{f'; {detail}' if detail else ''})."
            )
        super().__init__(msg)


@dataclass(frozen=True)
class BudgetReservation:
    reserved_usd: float
    estimated_input_tokens: int
    max_output_tokens: int


class BudgetTracker:
    """Thread-safe pre-call reservation + post-call true-up across Pass 1, Pass 2, and retries.

    Uses a :class:`threading.Condition` so parallel workers wait for in-flight requests to
    settle (releasing unused worst-case headroom) before declaring ``--max-cost`` exhausted.
    """

    def __init__(
        self,
        *,
        max_calls: int | None = None,
        max_cost_usd: float | None = None,
        input_rate_per_1m: float | None = None,
        output_rate_per_1m: float | None = None,
        worst_case_output_tokens: int = DEFAULT_WORST_CASE_OUTPUT_TOKENS,
    ) -> None:
        self.max_calls = max_calls
        self.max_cost_usd = max_cost_usd
        self.input_rate_per_1m = input_rate_per_1m
        self.output_rate_per_1m = output_rate_per_1m
        self.worst_case_output_tokens = max(256, int(worst_case_output_tokens))
        self._cond = threading.Condition(threading.Lock())
        self._in_flight: int = 0
        self.calls_made: int = 0
        self.spent_usd: float = 0.0
        self.reserved_usd: float = 0.0
        self.actual_input_tokens: int = 0
        self.actual_output_tokens: int = 0
        self.exhausted_error: BudgetExceededError | None = None

    def _cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        if self.input_rate_per_1m is None or self.output_rate_per_1m is None:
            return 0.0
        return (input_tokens / 1_000_000.0) * self.input_rate_per_1m + (
            output_tokens / 1_000_000.0
        ) * self.output_rate_per_1m

    def reserve(
        self,
        system_prompt: str,
        content: str,
        *,
        max_output_tokens: int | None = None,
    ) -> BudgetReservation:
        """Reserve budget atomically BEFORE sending a request (including retries)."""
        in_toks = estimate_tokens(system_prompt) + estimate_tokens(content) + 64
        out_cap = max_output_tokens or self.worst_case_output_tokens
        worst_usd = self._cost_usd(in_toks, out_cap)

        with self._cond:
            while True:
                if self.max_calls is not None and self.calls_made + 1 > self.max_calls:
                    err = BudgetExceededError(
                        "calls",
                        calls_used=self.calls_made,
                        max_calls=self.max_calls,
                        estimated_cost_usd=self.spent_usd + self.reserved_usd,
                        max_cost_usd=self.max_cost_usd,
                    )
                    self.exhausted_error = err
                    raise err
                if (
                    self.max_cost_usd is not None
                    and (self.spent_usd + self.reserved_usd + worst_usd) > self.max_cost_usd + 1e-12
                ):
                    # If other requests are still in flight and releasing their worst-case
                    # headroom could let this request fit, wait for them to settle first!
                    if self._in_flight > 0 and (
                        (self.spent_usd + worst_usd) <= self.max_cost_usd + 1e-12
                    ):
                        self._cond.wait()
                        continue
                    err = BudgetExceededError(
                        "cost",
                        calls_used=self.calls_made,
                        max_calls=self.max_calls,
                        estimated_cost_usd=self.spent_usd + self.reserved_usd,
                        max_cost_usd=self.max_cost_usd,
                        detail=f"next request worst-case ~${worst_usd:.4f}",
                    )
                    self.exhausted_error = err
                    raise err
                self.calls_made += 1
                self.reserved_usd += worst_usd
                self._in_flight += 1
                return BudgetReservation(
                    reserved_usd=worst_usd,
                    estimated_input_tokens=in_toks,
                    max_output_tokens=out_cap,
                )

    def settle(
        self,
        reservation: BudgetReservation,
        *,
        actual_input_tokens: int | None = None,
        actual_output_tokens: int | None = None,
        response_text: str | None = None,
        failed_before_response: bool = False,
        timed_out: bool = False,
    ) -> None:
        """True up the reservation immediately after receiving (or failing) a response.

        - ``timed_out=True``: conservatively charges ``estimated_input + max_output`` because
          the remote provider may still bill a timed-out request.
        - ``failed_before_response=True``: charges ``$0`` (connection refused, HTTP 429, etc.).
        """
        with self._cond:
            self._in_flight = max(0, self._in_flight - 1)
            self.reserved_usd = max(0.0, self.reserved_usd - reservation.reserved_usd)
            if actual_input_tokens is not None and actual_output_tokens is not None:
                in_t = max(0, int(actual_input_tokens))
                out_t = max(0, int(actual_output_tokens))
            elif timed_out:
                in_t = reservation.estimated_input_tokens
                out_t = reservation.max_output_tokens
            elif failed_before_response:
                in_t = 0
                out_t = 0
            else:
                in_t = reservation.estimated_input_tokens
                out_t = estimate_tokens(response_text or "")
            self.actual_input_tokens += in_t
            self.actual_output_tokens += out_t
            self.spent_usd += self._cost_usd(in_t, out_t)
            self._cond.notify_all()

    def snapshot(self) -> dict[str, Any]:
        with self._cond:
            return {
                "calls_made": self.calls_made,
                "max_calls": self.max_calls,
                "estimated_cost_usd": round(self.spent_usd + self.reserved_usd, 6),
                "max_cost_usd": self.max_cost_usd,
                "exhausted": self.exhausted_error is not None,
            }
