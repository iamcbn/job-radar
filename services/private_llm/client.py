from __future__ import annotations

import asyncio
import os
import re
from typing import Any, Mapping
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel

DEFAULT_INTERACTIVE_MODEL_ID = "Qwen/Qwen3-14B-AWQ"
DEFAULT_BATCH_MODEL_ID = "google/gemma-4-26B-A4B-it"


def resolve_llm_target(
    env: Mapping[str, str],
    *,
    prefer_batch: bool = False,
    model_id: str | None = None,
) -> tuple[str, str]:
    """Resolve (base_url, model_id) for batch L40S vs interactive L4 endpoints, falling back to PRIVATE_LLM_* / OPENAI_*."""
    batch_url = (env.get("BATCH_LLM_URL") or "").strip()
    if prefer_batch and batch_url:
        resolved_model = (model_id or env.get("BATCH_LLM_MODEL") or DEFAULT_BATCH_MODEL_ID).strip()
        return batch_url, resolved_model
    priv_url = (env.get("PRIVATE_LLM_URL") or env.get("OPENAI_BASE_URL") or "").strip()
    resolved_model = (
        model_id
        or env.get("PRIVATE_LLM_MODEL")
        or env.get("OPENAI_MODEL")
        or DEFAULT_INTERACTIVE_MODEL_ID
    ).strip()
    return priv_url, resolved_model


def _is_localhost_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "::1"}


def extra_body_for(model: str) -> dict[str, Any] | None:
    """Disable thinking blocks on Qwen3 thinking-capable models; skip non-thinking Instruct-2507."""
    low = model.lower()
    if "qwen3" in low and "instruct-2507" not in low:
        return {"chat_template_kwargs": {"enable_thinking": False}}
    return None


class PrivateLLMClient:
    """Thin async client for an OpenAI-compatible vLLM, Ollama, or hosted chat completions endpoint."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        *,
        max_concurrency: int = 8,
        first_read_timeout: float = 300.0,
        read_timeout: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        raw_url = (
            base_url
            if base_url is not None
            else (os.environ.get("PRIVATE_LLM_URL") or os.environ.get("OPENAI_BASE_URL") or "")
        )
        raw_key = (
            api_key
            if api_key is not None
            else (os.environ.get("PRIVATE_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or "")
        )
        resolved_url = raw_url.strip().rstrip("/")
        resolved_key = raw_key.strip()
        if not resolved_url:
            raise ValueError("PRIVATE_LLM_URL (or OPENAI_BASE_URL) must be provided or set in the environment.")
        if not resolved_key and not _is_localhost_url(resolved_url):
            raise ValueError(
                "PRIVATE_LLM_API_KEY (or OPENAI_API_KEY) must be provided for non-localhost endpoints."
            )

        self.base_url = resolved_url
        self.api_key = resolved_key
        self._first_read_timeout = first_read_timeout
        self._read_timeout = read_timeout
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._warmed_up = False
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers=headers,
            follow_redirects=True,
            transport=transport,
        )

    async def __aenter__(self) -> PrivateLLMClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _post_completion(
        self,
        payload: dict[str, Any],
        extra_body: dict[str, Any] | None = None,
    ) -> str:
        if extra_body:
            payload.update(extra_body)
        timeout = httpx.Timeout(
            connect=30.0,
            read=self._read_timeout if self._warmed_up else self._first_read_timeout,
            write=30.0,
            pool=self._first_read_timeout,
        )
        async with self._semaphore:
            resp = await self._client.post("/v1/chat/completions", json=payload, timeout=timeout)
            resp.raise_for_status()
            self._warmed_up = True
            return str(resp.json()["choices"][0]["message"]["content"])

    async def complete_json(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        schema: type[BaseModel],
        temperature: float = 0.0,
        max_tokens: int = 1024,
        extra_body: dict[str, Any] | None = None,
    ) -> str:
        """Send a schema-constrained chat completion request and return raw JSON text."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "schema": schema.model_json_schema(),
                },
            },
        }
        return await self._post_completion(payload, extra_body)

    async def complete_text(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 900,
        extra_body: dict[str, Any] | None = None,
    ) -> str:
        """Send a plain-text chat completion request and return trimmed assistant text."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        text = await self._post_completion(payload, extra_body)
        return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
