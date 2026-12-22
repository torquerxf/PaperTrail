"""Abstract base class for all chat model providers."""

from __future__ import annotations

import asyncio
import json
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from papertrail.llm.common import (
    arun_with_retry,
    backoff_delay,
    log_call,
    run_with_retry,
)
from papertrail.llm.errors import (
    InvalidRequestError,
    LLMError,
    UnsupportedFeatureError,
)
from papertrail.llm.types import (
    Capabilities,
    ChatChunk,
    ChatResponse,
    Message,
    ModelConfig,
    Usage,
)

SchemaT = TypeVar("SchemaT", bound=BaseModel)
_DONE = object()
_STANDARD_PARAMS = {"temperature", "max_tokens", "top_p", "stop", "seed", "extra"}


class BaseChatModel(ABC):
    """Provider-agnostic chat model interface (Template Method pattern)."""

    capabilities: Capabilities = Capabilities()

    def __init__(self, config: ModelConfig, *, log_prompts: bool = False) -> None:
        """Initialize the wrapper from a ModelConfig."""
        self.config = config
        self._log_prompts = log_prompts

    @property
    def provider(self) -> str:
        """Name of the registered provider."""
        return self.config.provider

    @property
    def model_name(self) -> str:
        """Name of the underlying model."""
        return self.config.model

    # ---- Public methods ----

    def chat(
        self,
        prompt: str | list[Message],
        system: str | None = None,
        **params: Any,
    ) -> ChatResponse:
        """Send a chat request and return a standard ChatResponse."""
        messages = self._normalize_messages(prompt, system)
        merged = self._merge_params(params)
        start = time.perf_counter()
        try:
            response, retries = run_with_retry(
                lambda: self._generate(messages, merged),
                self.config.max_retries,
            )
        except Exception as exc:
            log_call(
                provider=self.provider,
                model=self.model_name,
                latency_ms=(time.perf_counter() - start) * 1000,
                error=exc,
            )
            raise

        response.latency_ms = round((time.perf_counter() - start) * 1000, 1)
        log_call(
            provider=self.provider,
            model=self.model_name,
            latency_ms=response.latency_ms,
            usage=response.usage,
            finish_reason=response.finish_reason,
            retries=retries,
            log_prompts=self._log_prompts,
            debug_payload={"messages": [m.model_dump() for m in messages]},
        )
        return response

    def chat_stream(
        self,
        prompt: str | list[Message],
        system: str | None = None,
        **params: Any,
    ) -> Iterator[ChatChunk]:
        """Stream chat chunks; retries only before the first chunk is yielded."""
        self._require_streaming()
        messages = self._normalize_messages(prompt, system)
        merged = self._merge_params(params)
        start = time.perf_counter()
        finish_reason: str | None = None
        usage: Usage | None = None

        for attempt in range(self.config.max_retries + 1):
            yielded = False
            try:
                for chunk in self._stream(messages, merged):
                    yielded = True
                    if chunk.finish_reason is not None:
                        finish_reason = chunk.finish_reason
                    if chunk.usage is not None:
                        usage = chunk.usage
                    yield chunk
                log_call(
                    provider=self.provider,
                    model=self.model_name,
                    latency_ms=(time.perf_counter() - start) * 1000,
                    usage=usage,
                    finish_reason=finish_reason,
                    retries=attempt,
                    log_prompts=self._log_prompts,
                    debug_payload={"messages": [m.model_dump() for m in messages]},
                )
                return
            except LLMError as exc:
                if yielded or not exc.retryable or attempt >= self.config.max_retries:
                    log_call(
                        provider=self.provider,
                        model=self.model_name,
                        latency_ms=(time.perf_counter() - start) * 1000,
                        retries=attempt,
                        error=exc,
                    )
                    raise
                retry_after = getattr(exc, "retry_after", None)
                time.sleep(backoff_delay(attempt, retry_after))

    async def achat(
        self,
        prompt: str | list[Message],
        system: str | None = None,
        **params: Any,
    ) -> ChatResponse:
        """Async version of chat()."""
        messages = self._normalize_messages(prompt, system)
        merged = self._merge_params(params)
        start = time.perf_counter()
        try:
            response, retries = await arun_with_retry(
                lambda: self._agenerate(messages, merged),
                self.config.max_retries,
            )
        except Exception as exc:
            log_call(
                provider=self.provider,
                model=self.model_name,
                latency_ms=(time.perf_counter() - start) * 1000,
                error=exc,
            )
            raise

        response.latency_ms = round((time.perf_counter() - start) * 1000, 1)
        log_call(
            provider=self.provider,
            model=self.model_name,
            latency_ms=response.latency_ms,
            usage=response.usage,
            finish_reason=response.finish_reason,
            retries=retries,
            log_prompts=self._log_prompts,
            debug_payload={"messages": [m.model_dump() for m in messages]},
        )
        return response

    async def achat_stream(
        self,
        prompt: str | list[Message],
        system: str | None = None,
        **params: Any,
    ) -> AsyncIterator[ChatChunk]:
        """Async version of chat_stream()."""
        self._require_streaming()
        messages = self._normalize_messages(prompt, system)
        merged = self._merge_params(params)
        start = time.perf_counter()
        finish_reason: str | None = None
        usage: Usage | None = None

        for attempt in range(self.config.max_retries + 1):
            yielded = False
            try:
                async for chunk in self._astream(messages, merged):
                    yielded = True
                    if chunk.finish_reason is not None:
                        finish_reason = chunk.finish_reason
                    if chunk.usage is not None:
                        usage = chunk.usage
                    yield chunk
                log_call(
                    provider=self.provider,
                    model=self.model_name,
                    latency_ms=(time.perf_counter() - start) * 1000,
                    usage=usage,
                    finish_reason=finish_reason,
                    retries=attempt,
                    log_prompts=self._log_prompts,
                    debug_payload={"messages": [m.model_dump() for m in messages]},
                )
                return
            except LLMError as exc:
                if yielded or not exc.retryable or attempt >= self.config.max_retries:
                    log_call(
                        provider=self.provider,
                        model=self.model_name,
                        latency_ms=(time.perf_counter() - start) * 1000,
                        retries=attempt,
                        error=exc,
                    )
                    raise
                retry_after = getattr(exc, "retry_after", None)
                await asyncio.sleep(backoff_delay(attempt, retry_after))

    def chat_batch(
        self,
        prompts: list[str | list[Message]],
        max_concurrency: int = 5,
        system: str | None = None,
        **params: Any,
    ) -> list[ChatResponse | Exception]:
        """Run multiple prompts concurrently, keeping input order and catching per-item errors."""
        if not prompts:
            return []

        def _run_one(item: str | list[Message]) -> ChatResponse | Exception:
            try:
                return self.chat(item, system=system, **params)
            except Exception as exc:
                return exc

        with ThreadPoolExecutor(max_workers=max(1, max_concurrency)) as pool:
            return list(pool.map(_run_one, prompts))

    def chat_structured(
        self,
        prompt: str | list[Message],
        schema: type[SchemaT],
        system: str | None = None,
        **params: Any,
    ) -> SchemaT:
        """Ask for JSON matching a Pydantic schema, with one repair retry on failure."""
        schema_json = json.dumps(schema.model_json_schema())
        json_instruction = (
            "Respond ONLY with valid JSON matching this schema (no extra text):\n"
            f"{schema_json}"
        )
        full_system = f"{system}\n\n{json_instruction}" if system else json_instruction
        messages = self._normalize_messages(prompt, full_system)

        first = self.chat(messages, **params)
        try:
            return schema.model_validate_json(self._strip_code_fence(first.text))
        except (ValidationError, ValueError) as first_err:
            repair_messages = [
                *messages,
                Message(role="assistant", content=first.text),
                Message(
                    role="user",
                    content=(
                        f"Your JSON was invalid ({first_err}). "
                        "Return ONLY valid JSON matching the schema."
                    ),
                ),
            ]
            repaired = self.chat(repair_messages, **params)
            try:
                return schema.model_validate_json(self._strip_code_fence(repaired.text))
            except (ValidationError, ValueError) as second_err:
                raise InvalidRequestError(
                    f"Model output failed {schema.__name__} validation after retry: {second_err}"
                ) from second_err

    def count_tokens(self, text_or_messages: str | list[Message]) -> int:
        """Rough token estimate (~4 chars/token). Providers can override this."""
        if isinstance(text_or_messages, str):
            text = text_or_messages
        else:
            text = "\n".join(m.content for m in text_or_messages)
        return max(1, len(text) // 4) if text else 0

    async def aclose(self) -> None:
        """Close underlying network clients (override in providers if needed)."""

    async def __aenter__(self) -> BaseChatModel:
        """Support 'async with model:' usage."""
        return self

    async def __aexit__(self, *_: Any) -> None:
        """Close clients automatically when exiting 'async with'."""
        await self.aclose()

    # ---- Provider hooks ----

    @abstractmethod
    def _generate(
        self, messages: list[Message], params: dict[str, Any]
    ) -> ChatResponse:
        """Provider hook: run one sync chat completion."""

    @abstractmethod
    def _stream(
        self, messages: list[Message], params: dict[str, Any]
    ) -> Iterator[ChatChunk]:
        """Provider hook: yield ChatChunk items synchronously."""

    async def _agenerate(
        self, messages: list[Message], params: dict[str, Any]
    ) -> ChatResponse:
        """Optional async hook; defaults to running _generate in a worker thread."""
        return await asyncio.to_thread(self._generate, messages, params)

    async def _astream(
        self, messages: list[Message], params: dict[str, Any]
    ) -> AsyncIterator[ChatChunk]:
        """Optional async stream hook; defaults to iterating _stream in a worker thread."""
        iterator = iter(self._stream(messages, params))
        while True:
            chunk = await asyncio.to_thread(next, iterator, _DONE)
            if chunk is _DONE:
                break
            yield chunk  # type: ignore[misc]

    # ---- Internal helpers ----

    def _require_streaming(self) -> None:
        if not self.capabilities.streaming:
            raise UnsupportedFeatureError(
                f"{self.provider}:{self.model_name} does not support streaming."
            )

    @staticmethod
    def _normalize_messages(
        prompt: str | list[Message], system: str | None
    ) -> list[Message]:
        messages = (
            [Message(role="user", content=prompt)]
            if isinstance(prompt, str)
            else list(prompt)
        )
        if system:
            messages = [Message(role="system", content=system), *messages]
        return messages

    def _merge_params(self, call_params: dict[str, Any]) -> dict[str, Any]:
        merged = {**self.config.default_params, **call_params}
        if "tools" in merged and not self.capabilities.tool_calls:
            raise UnsupportedFeatureError(
                f"{self.provider}:{self.model_name} does not support tool calls."
            )
        if merged.get("json_mode") and not self.capabilities.json_mode:
            raise UnsupportedFeatureError(
                f"{self.provider}:{self.model_name} does not support native JSON mode."
            )

        unknown = set(merged) - _STANDARD_PARAMS
        if unknown:
            raise InvalidRequestError(
                f"Unknown parameter(s) {sorted(unknown)}. "
                "Pass provider-specific options inside extra={...}."
            )

        extra = {**self.config.extra, **merged.get("extra", {})}
        merged["extra"] = extra
        return merged

    @staticmethod
    def _strip_code_fence(text: str) -> str:
        cleaned = text.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if lines and lines[-1].strip() == "```":
                return "\n".join(lines[1:-1]).strip()
        return cleaned