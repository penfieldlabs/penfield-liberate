"""Modular LLM provider abstraction (see docs/ARCHITECTURE.md, Extract mode).

Adding a provider = one subclass + a registry entry. First-class: OpenAI and
OpenRouter (OpenAI-compatible /chat/completions); also Ollama and the Claude CLI.
Suggested defaults: OpenRouter ``deepseek/deepseek-chat`` (used for the prototype) or
OpenAI ``gpt-4o-mini``. Requires the ``extract`` extra (httpx) except claude-cli.
"""

from __future__ import annotations

import importlib
import json
import math
import os
import random
import re
import subprocess
import tempfile
import threading
import time
import urllib.parse
from abc import ABC, abstractmethod
from typing import Any

from ..util import sanitize_error_text
from .budget import BudgetTracker


def backoff_seconds(
    attempt: int, retry_after: str | None = None, base: float = 1.0, cap: float = 60.0
) -> float:
    """Compute bounded retry backoff honoring numeric ``Retry-After`` headers when present."""
    if retry_after:
        try:
            ra = float(retry_after)
            if math.isfinite(ra) and ra >= 0:
                return min(ra, cap)
        except ValueError:
            pass
    return min(cap, base * (2**attempt)) + random.uniform(0, 0.5)


# transient HTTP statuses worth retrying: 429 rate limit, 5xx, Cloudflare 529
_RETRYABLE_STATUS = {429, 500, 502, 503, 504, 529}


class _Retryable(Exception):
    """A transient failure (rate limit / 5xx / network). Retry with backoff."""

    def __init__(self, retry_after=None):
        super().__init__("retryable")
        self.retry_after = retry_after


# Default chunk size for cloud models (~12k-24k tokens even on dense code/JSON/logs; fits safely
# inside 32k context upstreams with system prompt + max_tokens=4096 headroom)
DEFAULT_CLOUD_CHUNK_CHARS = 48_000
_OLLAMA_DEFAULT_CTX_TOKENS = 8192
_OLLAMA_MIN_CHUNK_CHARS = 2000
_OLLAMA_CHARS_PER_TOKEN = 3
_OLLAMA_CTX_CACHE: dict[tuple[str, str], int] = {}
_OLLAMA_CTX_LOCK = threading.Lock()
_ANSI_ESCAPE_RE = re.compile(r"(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def _format_http_error_detail(resp: Any, *, api_key: str | None = None) -> str:
    """Extract a concise, secret-redacted error detail from a non-2xx HTTP response."""
    detail = ""
    try:
        data = resp.json()
    except Exception:  # noqa: BLE001
        data = None
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):
            msg = err.get("message")
            msg_s = msg.strip() if isinstance(msg, str) else ""
            raw_detail = ""
            meta = err.get("metadata")
            if isinstance(meta, dict):
                raw_val = meta.get("raw")
                if isinstance(raw_val, str) and raw_val.strip():
                    raw_s = raw_val.strip()
                    try:
                        raw_json = json.loads(raw_s)
                    except ValueError:
                        raw_json = None
                    if isinstance(raw_json, dict):
                        inner_err = raw_json.get("error")
                        if isinstance(inner_err, dict) and isinstance(
                            inner_err.get("message"), str
                        ):
                            raw_detail = inner_err["message"].strip()
                        elif isinstance(inner_err, str) and inner_err.strip():
                            raw_detail = inner_err.strip()
                        elif isinstance(raw_json.get("message"), str):
                            raw_detail = raw_json["message"].strip()
                    if not raw_detail:
                        raw_detail = raw_s
                prov_name = meta.get("provider_name")
                prov_s = prov_name.strip() if isinstance(prov_name, str) else ""
                if raw_detail and raw_detail not in msg_s:
                    prefix = f"{prov_s}: " if prov_s else ""
                    detail = f"{msg_s} ({prefix}{raw_detail})" if msg_s else f"{prefix}{raw_detail}"
                else:
                    detail = msg_s
            else:
                detail = msg_s
        elif isinstance(err, str) and err.strip():
            detail = err.strip()
        elif isinstance(data.get("message"), str) and data["message"].strip():
            detail = data["message"].strip()
        elif isinstance(data.get("detail"), str) and data["detail"].strip():
            detail = data["detail"].strip()
    if not detail:
        raw_text = getattr(resp, "text", None)
        if isinstance(raw_text, str) and raw_text.strip():
            detail = raw_text.strip()
    detail = re.sub(r"\s+", " ", detail).strip()
    detail = _ANSI_ESCAPE_RE.sub("", detail)
    detail = _CONTROL_CHAR_RE.sub("", detail).strip()
    if api_key and api_key in detail:
        detail = detail.replace(api_key, "<redacted>")
    detail = sanitize_error_text(detail)
    if len(detail) > 300:
        detail = detail[:297].rstrip() + "..."
    if not detail:
        reason = getattr(resp, "reason_phrase", None)
        detail = str(reason).strip() if reason else "request failed"
    return detail


class LLMProvider(ABC):
    name = ""
    default_model = ""

    def __init__(self, model: str | None = None, api_key: str | None = None):
        self.model = model or self.default_model
        self.api_key = api_key
        self._http_client: Any = None
        self._http_lock = threading.Lock()
        self.budget: BudgetTracker | None = None

    def _get_http_client(self, *, timeout: float = 120.0):
        """Lazy, thread-safe pooled httpx.Client for keep-alive reuse across concurrent calls."""
        import httpx

        with self._http_lock:
            if self._http_client is None:
                self._http_client = httpx.Client(timeout=timeout)
            return self._http_client

    def close(self) -> None:
        with self._http_lock:
            if self._http_client is not None:
                self._http_client.close()
                self._http_client = None

    @abstractmethod
    def extract(self, system_prompt: str, content: str) -> str:
        """Return the model's raw text response."""

    def validate_credentials(self) -> None:
        """Fail fast before any writes or LLM calls if required credentials are missing."""
        return None

    def get_chunk_chars(self) -> int:
        """Recommended max characters per extraction chunk for this provider/model."""
        return DEFAULT_CLOUD_CHUNK_CHARS

    def _retry(self, fn, attempts: int = 5):
        """Retry transient failures with exponential backoff + jitter, honoring the
        provider's Retry-After header when present (OpenAI and OpenRouter both send it
        on 429). Non-retryable errors (e.g. 4xx auth/validation) propagate immediately."""
        last: Exception | None = None
        for i in range(attempts):
            try:
                return fn()
            except _Retryable as exc:
                last = exc
                if i == attempts - 1:
                    break
                base = backoff_seconds(i, exc.retry_after)
                time.sleep(base + random.uniform(0, base * 0.25))  # jitter
        raise last  # type: ignore[misc]


class _OpenAICompatible(LLMProvider):
    base_url = ""
    key_envs: tuple[str, ...] = ()

    def __init__(self, model: str | None = None, api_key: str | None = None):
        super().__init__(model, api_key or _first_env(self.key_envs))

    def validate_credentials(self) -> None:
        if not self.api_key:
            envs = " or ".join(self.key_envs) if self.key_envs else "LLM_API_KEY"
            raise RuntimeError(
                f"Missing API key for provider {self.name!r}. Set {envs} in your environment."
            )
        importlib.import_module("httpx")

    def _post_json(self, url: str, *, headers: dict | None, json_body: dict, timeout: float):
        import httpx

        # Use pooled httpx.Client in production, while honoring monkeypatched httpx.post in tests.
        post_fn = getattr(httpx, "post", None)
        if post_fn is not None and getattr(post_fn, "__module__", "") != "httpx._api":
            return post_fn(url, headers=headers, json=json_body, timeout=timeout)
        client = self._get_http_client(timeout=timeout)
        return client.post(url, headers=headers, json=json_body, timeout=timeout)

    def extract(self, system_prompt: str, content: str) -> str:
        self.validate_credentials()
        import httpx

        use_response_format = [True]

        def call():
            body = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": content},
                ],
                "temperature": 0.2,
            }
            if use_response_format[0]:
                body["response_format"] = {"type": "json_object"}
            budget = self.budget
            reservation = budget.reserve(system_prompt, content) if budget is not None else None
            if reservation is not None:
                body["max_tokens"] = reservation.max_output_tokens
            settled = False
            try:
                try:
                    resp = self._post_json(
                        f"{self.base_url}/chat/completions",
                        headers={"Authorization": f"Bearer {self.api_key}"},
                        json_body=body,
                        timeout=120.0,
                    )
                except (httpx.TimeoutException, TimeoutError) as e:
                    if budget is not None and reservation is not None:
                        budget.settle(reservation, timed_out=True)
                        settled = True
                    raise _Retryable() from e
                except httpx.TransportError as e:
                    if budget is not None and reservation is not None:
                        budget.settle(reservation, failed_before_response=True)
                        settled = True
                    raise _Retryable() from e
                if resp.status_code in _RETRYABLE_STATUS:  # honor Retry-After on 429/5xx
                    if budget is not None and reservation is not None:
                        budget.settle(reservation, failed_before_response=True)
                        settled = True
                    raise _Retryable(resp.headers.get("retry-after"))
                if resp.status_code == 400 and use_response_format[0]:
                    low_txt = (resp.text or "").lower()
                    if "response_format" in low_txt or "json_object" in low_txt:
                        if budget is not None and reservation is not None:
                            budget.settle(reservation, failed_before_response=True)
                            settled = True
                        use_response_format[0] = False
                        body.pop("response_format", None)
                        reservation = (
                            budget.reserve(system_prompt, content) if budget is not None else None
                        )
                        settled = False
                        try:
                            resp = self._post_json(
                                f"{self.base_url}/chat/completions",
                                headers={"Authorization": f"Bearer {self.api_key}"},
                                json_body=body,
                                timeout=120.0,
                            )
                        except (httpx.TimeoutException, TimeoutError) as e:
                            if budget is not None and reservation is not None:
                                budget.settle(reservation, timed_out=True)
                                settled = True
                            raise _Retryable() from e
                        except httpx.TransportError as e:
                            if budget is not None and reservation is not None:
                                budget.settle(reservation, failed_before_response=True)
                                settled = True
                            raise _Retryable() from e
                        if resp.status_code in _RETRYABLE_STATUS:
                            if budget is not None and reservation is not None:
                                budget.settle(reservation, failed_before_response=True)
                                settled = True
                            raise _Retryable(resp.headers.get("retry-after"))
                if resp.status_code >= 400:  # other 4xx (auth/validation) => fatal, no retry
                    detail = _format_http_error_detail(resp, api_key=self.api_key)
                    raise RuntimeError(f"HTTP {resp.status_code} from {self.name}: {detail}")
                payload = resp.json()
                if not isinstance(payload, dict):
                    raise RuntimeError(
                        f"Malformed LLM response from {self.name}: expected JSON object"
                    )
                if payload.get("error"):
                    err = payload["error"]
                    err_code = err.get("code") if isinstance(err, dict) else None
                    try:
                        code_int = int(err_code) if err_code is not None else None
                    except (TypeError, ValueError):
                        code_int = None
                    if code_int in _RETRYABLE_STATUS:
                        if budget is not None and reservation is not None:
                            budget.settle(reservation, failed_before_response=True)
                            settled = True
                        raise _Retryable(resp.headers.get("retry-after"))
                    raise RuntimeError(f"LLM API error from {self.name}: {err}")
                choices = payload.get("choices")
                if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                    raise RuntimeError(f"Malformed LLM response from {self.name}: missing choices")
                msg = choices[0].get("message")
                if not isinstance(msg, dict) or not isinstance(msg.get("content"), str):
                    raise RuntimeError(
                        f"Malformed LLM response from {self.name}: missing message.content"
                    )
                raw_usage = payload.get("usage")
                usage = raw_usage if isinstance(raw_usage, dict) else {}
                in_toks = usage.get("prompt_tokens")
                out_toks = usage.get("completion_tokens")
                if budget is not None and reservation is not None:
                    budget.settle(
                        reservation,
                        actual_input_tokens=in_toks if isinstance(in_toks, int) else None,
                        actual_output_tokens=out_toks if isinstance(out_toks, int) else None,
                        response_text=msg["content"],
                    )
                    settled = True
                return msg["content"]
            finally:
                if not settled and budget is not None and reservation is not None:
                    budget.settle(reservation, failed_before_response=True)

        return self._retry(call)


class OpenAIProvider(_OpenAICompatible):
    name = "openai"
    base_url = "https://api.openai.com/v1"
    default_model = "gpt-4o-mini"
    key_envs = ("OPENAI_API_KEY", "LLM_API_KEY")


class OpenRouterProvider(_OpenAICompatible):
    name = "openrouter"
    base_url = "https://openrouter.ai/api/v1"
    default_model = "deepseek/deepseek-chat"
    key_envs = ("OPENROUTER_API_KEY", "LLM_API_KEY")


class OllamaProvider(LLMProvider):
    name = "ollama"
    default_model = "llama3.1"

    def validate_credentials(self) -> None:
        importlib.import_module("httpx")

    def _base_url(self) -> str:
        return (
            os.environ.get("LIBERATE_OLLAMA_BASE_URL")
            or os.environ.get("OLLAMA_BASE_URL")
            or os.environ.get("PENGRAM_OLLAMA_BASE_URL")  # deprecated fallback
            or "http://localhost:11434"
        ).rstrip("/")

    def target_host(self) -> str:
        """Return the normalized host[:port] of the configured Ollama endpoint."""
        parts = urllib.parse.urlsplit(self._base_url())
        return parts.netloc or self._base_url()

    def is_local_loopback(self) -> bool:
        """Return True ONLY when the Ollama endpoint targets a local loopback address."""
        parts = urllib.parse.urlsplit(self._base_url())
        host = (parts.hostname or "").lower()
        return host in {"localhost", "127.0.0.1", "::1"}

    def detect_context_tokens(self) -> int:
        """Query Ollama ``/api/show`` for ``num_ctx``; fallback to 8192 tokens."""
        base = self._base_url()
        cache_key = (base, self.model)
        with _OLLAMA_CTX_LOCK:
            if cache_key in _OLLAMA_CTX_CACHE:
                return _OLLAMA_CTX_CACHE[cache_key]
        ctx = _OLLAMA_DEFAULT_CTX_TOKENS
        try:
            import httpx

            resp = httpx.post(
                f"{base}/api/show",
                json={"name": self.model},
                timeout=5,
            )
            if resp.status_code == 200:
                data = resp.json()
                ctx = _parse_ollama_num_ctx(data)
        except Exception:  # noqa: BLE001
            ctx = _OLLAMA_DEFAULT_CTX_TOKENS
        with _OLLAMA_CTX_LOCK:
            _OLLAMA_CTX_CACHE[cache_key] = ctx
        return ctx

    def get_chunk_chars(self) -> int:
        ctx_tokens = self.detect_context_tokens()
        # Reserve 25% of context window for system prompt + structured JSON response.
        usable_tokens = int(ctx_tokens * 0.75)
        return max(_OLLAMA_MIN_CHUNK_CHARS, usable_tokens * _OLLAMA_CHARS_PER_TOKEN)

    def extract(self, system_prompt: str, content: str) -> str:
        import httpx

        base = self._base_url()
        ctx_tokens = self.detect_context_tokens()

        def call():
            body = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": content},
                ],
                "format": "json",
                "stream": False,
                "options": {"num_ctx": ctx_tokens},
            }
            budget = self.budget
            reservation = budget.reserve(system_prompt, content) if budget is not None else None
            settled = False
            try:
                try:
                    post_fn = getattr(httpx, "post", None)
                    if post_fn is not None and getattr(post_fn, "__module__", "") != "httpx._api":
                        resp = post_fn(f"{base}/api/chat", json=body, timeout=300)
                    else:
                        resp = self._get_http_client(timeout=300.0).post(
                            f"{base}/api/chat", json=body, timeout=300.0
                        )
                except (httpx.TimeoutException, TimeoutError) as e:
                    if budget is not None and reservation is not None:
                        budget.settle(reservation, timed_out=True)
                        settled = True
                    raise _Retryable() from e
                except httpx.TransportError as e:
                    if budget is not None and reservation is not None:
                        budget.settle(reservation, failed_before_response=True)
                        settled = True
                    raise _Retryable() from e
                if resp.status_code in _RETRYABLE_STATUS:
                    raise _Retryable(resp.headers.get("retry-after"))
                if resp.status_code >= 400:
                    detail = _format_http_error_detail(resp, api_key=self.api_key)
                    raise RuntimeError(f"HTTP {resp.status_code} from {self.name}: {detail}")
                payload = resp.json()
                text_out = payload["message"]["content"]
                if budget is not None and reservation is not None:
                    in_t = payload.get("prompt_eval_count")
                    out_t = payload.get("eval_count")
                    budget.settle(
                        reservation,
                        actual_input_tokens=in_t if isinstance(in_t, int) else None,
                        actual_output_tokens=out_t if isinstance(out_t, int) else None,
                        response_text=text_out,
                    )
                    settled = True
                return text_out
            finally:
                if not settled and budget is not None and reservation is not None:
                    budget.settle(reservation, failed_before_response=True)

        return self._retry(call)


def _parse_ollama_num_ctx(data: dict) -> int:
    """Extract ``num_ctx`` from an Ollama ``/api/show`` JSON payload."""
    params = data.get("parameters") or ""
    if isinstance(params, str):
        for line in params.splitlines():
            parts = line.strip().split()
            if len(parts) >= 2 and parts[0] == "num_ctx":
                try:
                    val = int(parts[-1])
                    if val > 0:
                        return val
                except ValueError:
                    break
    top_ctx = data.get("num_ctx")
    if isinstance(top_ctx, int) and top_ctx > 0:
        return top_ctx
    model_info = data.get("model_info")
    if isinstance(model_info, dict):
        for k, v in model_info.items():
            if k.endswith(".context_length") and isinstance(v, int) and v > 0:
                return v
    return _OLLAMA_DEFAULT_CTX_TOKENS


_CLAUDE_CLI_REQUIRED_FLAGS: tuple[str, ...] = (
    "--tools",
    "--strict-mcp-config",
    "--setting-sources",
    "--disable-slash-commands",
    "--no-session-persistence",
)


class ClaudeCLIProvider(LLMProvider):
    name = "claude-cli"
    default_model = "claude-haiku-4-5-20251001"

    def __init__(self, model: str | None = None, api_key: str | None = None):
        super().__init__(model, api_key)
        self._cli_verified = False

    def validate_credentials(self) -> None:
        """Verify ``claude`` is installed and supports all required sandbox lockdown flags."""
        if self._cli_verified:
            return
        try:
            probe = subprocess.run(
                ["claude", "--help"],
                capture_output=True,
                text=True,
                timeout=15,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                "claude CLI not found on PATH. Install Claude Code or choose another "
                "--llm-provider."
            ) from exc
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"Failed to probe claude CLI capabilities: {exc}") from exc

        help_text = (probe.stdout or "") + "\n" + (probe.stderr or "")
        if probe.returncode != 0:
            raise RuntimeError(
                f"claude --help failed (exit {probe.returncode}): {help_text[:200].strip()}"
            )
        missing = [flag for flag in _CLAUDE_CLI_REQUIRED_FLAGS if flag not in help_text]
        if missing:
            raise RuntimeError(
                "Refusing to run claude-cli: installed 'claude' CLI does not support required "
                f"sandbox flags ({', '.join(missing)}). Upgrade Claude Code so untrusted chat "
                "content cannot access tools, MCP servers, or project settings."
            )
        self._cli_verified = True

    def extract(self, system_prompt: str, content: str) -> str:
        self.validate_credentials()

        def call():
            budget = self.budget
            reservation = budget.reserve(system_prompt, content) if budget is not None else None
            settled = False
            try:
                with tempfile.TemporaryDirectory(prefix="liberate-claude-sandbox-") as sandbox_dir:
                    try:
                        out = subprocess.run(
                            [
                                "claude",
                                "--model",
                                self.model,
                                "--system-prompt",
                                system_prompt,
                                "--tools",
                                "",
                                "--strict-mcp-config",
                                "--setting-sources",
                                "",
                                "--disable-slash-commands",
                                "--no-session-persistence",
                                "-p",
                            ],
                            input=content,
                            capture_output=True,
                            text=True,
                            cwd=sandbox_dir,
                            timeout=300,
                        )
                    except subprocess.TimeoutExpired as e:
                        if budget is not None and reservation is not None:
                            budget.settle(reservation, timed_out=True)
                            settled = True
                        raise _Retryable() from e
                if out.returncode != 0:
                    raise (
                        _Retryable()
                        if "rate" in out.stderr.lower()
                        else RuntimeError(out.stderr[:200])
                    )
                if budget is not None and reservation is not None:
                    budget.settle(reservation, response_text=out.stdout)
                    settled = True
                return out.stdout
            finally:
                if not settled and budget is not None and reservation is not None:
                    budget.settle(reservation, failed_before_response=True)

        return self._retry(call)


_PROVIDERS: dict[str, type[LLMProvider]] = {
    p.name: p for p in (OpenAIProvider, OpenRouterProvider, OllamaProvider, ClaudeCLIProvider)
}


def get_provider(name: str = "openrouter", model: str | None = None) -> LLMProvider:
    cls = _PROVIDERS.get(name)
    if cls is None:
        raise ValueError(f"Unknown provider {name!r}. Available: {sorted(_PROVIDERS)}")
    return cls(model=model)


def _first_env(names: tuple[str, ...]) -> str | None:
    for n in names:
        if os.environ.get(n):
            return os.environ[n]
    return None
