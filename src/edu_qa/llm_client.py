"""OpenAI-compatible LLM client with nokey-first, DeepSeek-fallback, true SSE streaming, and thread-safe budget cap."""

from __future__ import annotations

from dataclasses import dataclass
import http.client
import json
import os
import threading
from typing import Callable, Iterator
import urllib.error
import urllib.request


_NET_ERRORS = (
    urllib.error.URLError,
    http.client.HTTPException,
    TimeoutError,
    json.JSONDecodeError,
    OSError,
)


@dataclass(frozen=True)
class LLMCallResult:
    text: str
    provider: str
    model: str
    estimated_cost_usd: float = 0.0
    fallback_reason: str | None = None


class BudgetExceededError(RuntimeError):
    """Raised when cumulative paid fallback spend would exceed the configured USD cap."""


class ManagedDeltaStream:
    """Iterator wrapper guaranteeing idempotent stream close & budget settlement even if never iterated."""

    def __init__(
        self,
        first_delta: str,
        underlying: Iterator[str],
        on_close: Callable[[int], None],
    ) -> None:
        self._first_delta: str | None = first_delta
        self._underlying = underlying
        self._on_close = on_close
        self._emitted_chars = 0
        self._closed = False
        self._lock = threading.Lock()

    def __iter__(self) -> "ManagedDeltaStream":
        return self

    def __next__(self) -> str:
        if self._closed:
            raise StopIteration
        if self._first_delta is not None:
            delta = self._first_delta
            self._first_delta = None
            self._emitted_chars += len(delta)
            return delta
        try:
            delta = next(self._underlying)
            self._emitted_chars += len(delta)
            return delta
        except StopIteration:
            self.close()
            raise
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        try:
            close_fn = getattr(self._underlying, "close", None)
            if callable(close_fn):
                close_fn()
        finally:
            self._on_close(self._emitted_chars)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class FallbackLLMClient:
    """Calls Vist233/nokey first, then falls back to DeepSeek API under a thread-safe USD budget cap."""

    # DeepSeek-V3 / deepseek-chat conservative pricing ceiling (USD per 1M tokens)
    DEEPSEEK_INPUT_USD_PER_M = 0.28
    DEEPSEEK_OUTPUT_USD_PER_M = 0.42

    def __init__(
        self,
        nokey_base_url: str | None = None,
        nokey_model: str | None = None,
        deepseek_base_url: str | None = None,
        deepseek_api_key: str | None = None,
        deepseek_model: str | None = None,
        max_budget_usd: float = 1.0,
        timeout_sec: float = 25.0,
        enable_remote: bool = True,
    ) -> None:
        self.nokey_base_url = (
            nokey_base_url or os.environ.get("NOKEY_BASE_URL") or "http://127.0.0.1:4141/v1"
        ).rstrip("/")
        self.nokey_model = nokey_model or os.environ.get("NOKEY_MODEL") or "auto"

        self.deepseek_base_url = (
            deepseek_base_url or os.environ.get("DEEPSEEK_BASE_URL") or "https://api.deepseek.com/v1"
        ).rstrip("/")
        self.deepseek_api_key = (
            deepseek_api_key if deepseek_api_key is not None else os.environ.get("DEEPSEEK_API_KEY", "")
        )
        self.deepseek_model = deepseek_model or os.environ.get("DEEPSEEK_MODEL") or "deepseek-chat"

        self.max_budget_usd = max(0.0, float(max_budget_usd))
        self.spent_usd: float = 0.0
        self._reserved_usd: float = 0.0
        self._budget_lock = threading.Lock()
        self.timeout_sec = timeout_sec
        self.enable_remote = enable_remote

    def _estimate_deepseek_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            prompt_tokens * self.DEEPSEEK_INPUT_USD_PER_M
            + completion_tokens * self.DEEPSEEK_OUTPUT_USD_PER_M
        ) / 1_000_000.0

    def _reserve_budget(self, projected_cost: float) -> float:
        with self._budget_lock:
            committed = self.spent_usd + self._reserved_usd
            if committed + projected_cost > self.max_budget_usd + 1e-12:
                raise BudgetExceededError(
                    f"DeepSeek budget cap ${self.max_budget_usd:.2f} would be exceeded "
                    f"(spent=${self.spent_usd:.4f}, reserved=${self._reserved_usd:.4f}, projected=${projected_cost:.4f})"
                )
            self._reserved_usd += projected_cost
            return projected_cost

    def _settle_budget(self, reserved_cost: float, actual_cost: float) -> None:
        with self._budget_lock:
            self._reserved_usd = max(0.0, self._reserved_usd - reserved_cost)
            # Never exceed reserved ceiling in case of char-vs-token estimate drift
            bounded_actual = min(max(0.0, actual_cost), reserved_cost)
            self.spent_usd += bounded_actual

    def _open_request(self, base_url: str, req: urllib.request.Request):
        if "127.0.0.1" in base_url or "localhost" in base_url:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            return opener.open(req, timeout=self.timeout_sec)
        return urllib.request.urlopen(req, timeout=self.timeout_sec)

    def _build_chat_request(
        self,
        base_url: str,
        api_key: str,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
        stream: bool,
    ) -> urllib.request.Request:
        url = f"{base_url}/chat/completions"
        payload: dict = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": stream,
        }
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return urllib.request.Request(
            url=url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )

    def _post_chat(
        self,
        base_url: str,
        api_key: str,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
    ) -> dict:
        req = self._build_chat_request(
            base_url=base_url,
            api_key=api_key,
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=False,
        )
        with self._open_request(base_url, req) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _iter_sse_deltas(
        self,
        base_url: str,
        api_key: str,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
    ) -> Iterator[str]:
        req = self._build_chat_request(
            base_url=base_url,
            api_key=api_key,
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=True,
        )
        resp = self._open_request(base_url, req)
        try:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line or not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                content = delta.get("content")
                if content:
                    yield str(content)
        finally:
            try:
                resp.close()
            except Exception:
                pass

    def chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 512,
        temperature: float = 0.3,
    ) -> LLMCallResult | None:
        if not self.enable_remote:
            return None

        nokey_err: str | None = None
        # 1. Primary: Vist233/nokey (free local endpoint, no key required)
        try:
            data = self._post_chat(
                base_url=self.nokey_base_url,
                api_key="nokey",
                model=self.nokey_model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            content = (data.get("choices") or [{}])[0].get("message", {}).get("content", "").strip()
            if content:
                return LLMCallResult(
                    text=content,
                    provider="nokey",
                    model=data.get("model") or self.nokey_model,
                    estimated_cost_usd=0.0,
                )
            nokey_err = "nokey returned empty content"
        except _NET_ERRORS as exc:
            nokey_err = f"nokey unavailable: {exc}"

        # 2. Fallback: DeepSeek API with strict thread-safe USD budget cap (<= $1.00 by default)
        if not self.deepseek_api_key:
            return None

        approx_prompt_tokens = sum(len(m.get("content", "")) for m in messages)
        projected_cost = self._estimate_deepseek_cost(approx_prompt_tokens, max_tokens)
        reserved = self._reserve_budget(projected_cost)
        actual_cost = 0.0

        try:
            data = self._post_chat(
                base_url=self.deepseek_base_url,
                api_key=self.deepseek_api_key,
                model=self.deepseek_model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            content = (data.get("choices") or [{}])[0].get("message", {}).get("content", "").strip()
            usage = data.get("usage") or {}
            prompt_tokens = int(usage.get("prompt_tokens") or approx_prompt_tokens)
            completion_tokens = int(usage.get("completion_tokens") or len(content))
            actual_cost = self._estimate_deepseek_cost(prompt_tokens, completion_tokens)
            if content:
                return LLMCallResult(
                    text=content,
                    provider="deepseek",
                    model=data.get("model") or self.deepseek_model,
                    estimated_cost_usd=round(actual_cost, 6),
                    fallback_reason=nokey_err,
                )
        except _NET_ERRORS:
            return None
        finally:
            self._settle_budget(reserved, actual_cost)

        return None

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 512,
        temperature: float = 0.3,
    ) -> tuple[str, str, ManagedDeltaStream] | None:
        """True SSE streaming with nokey-first -> DeepSeek fallback and deterministic budget settlement."""
        if not self.enable_remote:
            return None

        # 1. Primary: Vist233/nokey streaming
        nokey_iter = None
        try:
            nokey_iter = self._iter_sse_deltas(
                base_url=self.nokey_base_url,
                api_key="nokey",
                model=self.nokey_model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            first_delta = next(nokey_iter, None)
            if first_delta:
                return ("nokey", self.nokey_model, ManagedDeltaStream(first_delta, nokey_iter, lambda _: None))
            close_fn = getattr(nokey_iter, "close", None)
            if callable(close_fn):
                close_fn()
        except _NET_ERRORS:
            if nokey_iter is not None:
                close_fn = getattr(nokey_iter, "close", None)
                if callable(close_fn):
                    close_fn()

        # 2. Fallback: DeepSeek streaming under thread-safe budget reservation
        if not self.deepseek_api_key:
            return None

        approx_prompt_tokens = sum(len(m.get("content", "")) for m in messages)
        projected_cost = self._estimate_deepseek_cost(approx_prompt_tokens, max_tokens)
        reserved = self._reserve_budget(projected_cost)

        ds_iter = None
        try:
            ds_iter = self._iter_sse_deltas(
                base_url=self.deepseek_base_url,
                api_key=self.deepseek_api_key,
                model=self.deepseek_model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            first_delta = next(ds_iter, None)
        except _NET_ERRORS:
            if ds_iter is not None:
                close_fn = getattr(ds_iter, "close", None)
                if callable(close_fn):
                    close_fn()
            self._settle_budget(reserved, 0.0)
            return None
        except BaseException:
            if ds_iter is not None:
                close_fn = getattr(ds_iter, "close", None)
                if callable(close_fn):
                    close_fn()
            self._settle_budget(reserved, 0.0)
            raise

        if not first_delta:
            close_fn = getattr(ds_iter, "close", None)
            if callable(close_fn):
                close_fn()
            self._settle_budget(reserved, 0.0)
            return None

        def _settle(emitted_chars: int) -> None:
            # Conservative token estimate capped at max_tokens so settlement never exceeds reserved budget
            est_tokens = min(max_tokens, max(emitted_chars, 1))
            actual = self._estimate_deepseek_cost(approx_prompt_tokens, est_tokens)
            self._settle_budget(reserved, actual)

        return ("deepseek", self.deepseek_model, ManagedDeltaStream(first_delta, ds_iter, _settle))
