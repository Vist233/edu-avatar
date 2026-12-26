"""OpenAI-compatible LLM client with nokey-first, DeepSeek-fallback, and hard budget cap."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import urllib.error
import urllib.request


@dataclass(frozen=True)
class LLMCallResult:
    text: str
    provider: str
    model: str
    estimated_cost_usd: float = 0.0
    fallback_reason: str | None = None


class BudgetExceededError(RuntimeError):
    """Raised when cumulative paid fallback spend would exceed the configured USD cap."""


class FallbackLLMClient:
    """Calls Vist233/nokey first, then falls back to DeepSeek API under a strict USD budget cap."""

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
        self.timeout_sec = timeout_sec
        self.enable_remote = enable_remote

    def _estimate_deepseek_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            prompt_tokens * self.DEEPSEEK_INPUT_USD_PER_M
            + completion_tokens * self.DEEPSEEK_OUTPUT_USD_PER_M
        ) / 1_000_000.0

    def _post_chat(
        self,
        base_url: str,
        api_key: str,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
    ) -> dict:
        url = f"{base_url}/chat/completions"
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        req = urllib.request.Request(
            url=url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        if "127.0.0.1" in base_url or "localhost" in base_url:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(req, timeout=self.timeout_sec) as resp:
                return json.loads(resp.read().decode("utf-8"))
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))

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
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            nokey_err = f"nokey unavailable: {exc}"

        # 2. Fallback: DeepSeek API with strict USD budget cap (<= $1.00 by default)
        if not self.deepseek_api_key:
            return None

        # Pre-flight conservative cost estimate before making a paid call
        approx_prompt_tokens = sum(len(m.get("content", "")) for m in messages)
        projected_cost = self._estimate_deepseek_cost(approx_prompt_tokens, max_tokens)
        if self.spent_usd + projected_cost > self.max_budget_usd:
            raise BudgetExceededError(
                f"DeepSeek budget cap ${self.max_budget_usd:.2f} would be exceeded "
                f"(spent=${self.spent_usd:.4f}, projected=${projected_cost:.4f})"
            )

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
            self.spent_usd += actual_cost
            if content:
                return LLMCallResult(
                    text=content,
                    provider="deepseek",
                    model=data.get("model") or self.deepseek_model,
                    estimated_cost_usd=round(actual_cost, 6),
                    fallback_reason=nokey_err,
                )
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            return None

        return None
