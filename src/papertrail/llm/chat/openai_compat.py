"""OpenAI-compatible chat provider (works with OpenRouter, OpenAI, Ollama, vLLM)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from typing import Any

import openai

from papertrail.llm.chat.base import BaseChatModel
from papertrail.llm.errors import (
    AuthenticationError,
    ContentFilterError,
    ContextLengthExceededError,
    InvalidRequestError,
    LLMError,
    ProviderUnavailableError,
    RateLimitError,
)
from papertrail.llm.registry import register_chat
from papertrail.llm.types import (
    Capabilities,
    ChatChunk,
    ChatResponse,
    Message,
    ModelConfig,
    Usage,
)


def _map_openai_error(exc: Exception) -> LLMError:
    """Convert OpenAI SDK exceptions into our standard LLMError types."""
    if isinstance(exc, openai.AuthenticationError):
        return AuthenticationError(str(exc))

    if isinstance(exc, openai.RateLimitError):
        retry_after = None
        if exc.response is not None:
            raw_header = exc.response.headers.get("retry-after")
            if raw_header:
                try:
                    retry_after = float(raw_header)
                except ValueError:
                    retry_after = None
        return RateLimitError(str(exc), retry_after=retry_after)

    if isinstance(exc, (openai.APITimeoutError, openai.APIConnectionError, openai.InternalServerError)):
        return ProviderUnavailableError(str(exc))

    if isinstance(exc, openai.BadRequestError):
        msg = str(exc).lower()
        if "context" in msg or "maximum context" in msg or "too many tokens" in msg:
            return ContextLengthExceededError(str(exc))
        if "content_filter" in msg or "safety" in msg or "policy" in msg:
            return ContentFilterError(str(exc))
        return InvalidRequestError(str(exc))

    if isinstance(exc, openai.APIStatusError):
        if exc.status_code >= 500:
            return ProviderUnavailableError(str(exc))
        return InvalidRequestError(str(exc))

    return ProviderUnavailableError(str(exc))


@register_chat("openai_compat")
class OpenAICompatChatModel(BaseChatModel):
    """Chat wrapper for any OpenAI-compatible API endpoint."""

    capabilities = Capabilities(
        streaming=True,
        json_mode=True,
        tool_calls=False,
        vision=False,
        max_context=128_000,
    )

    def __init__(self, config: ModelConfig, *, log_prompts: bool = False) -> None:
        super().__init__(config, log_prompts=log_prompts)
        if not config.api_key:
            raise AuthenticationError("Missing api_key in ModelConfig.")

        # Disable SDK retries so BaseChatModel controls retry backoff cleanly
        client_kwargs: dict[str, Any] = {
            "api_key": config.api_key,
            "base_url": config.base_url,
            "timeout": config.timeout,
            "max_retries": 0,
        }
        self._client = openai.OpenAI(**client_kwargs)
        self._async_client = openai.AsyncOpenAI(**client_kwargs)

    def _to_request(self, messages: list[Message], params: dict[str, Any]) -> dict[str, Any]:
        """Convert our Message list and standard params into OpenAI request kwargs."""
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": [
                {k: v for k, v in m.model_dump().items() if v is not None}
                for m in messages
            ],
        }
        for key in ("temperature", "max_tokens", "top_p", "stop", "seed"):
            if key in params and params[key] is not None:
                payload[key] = params[key]

        extra = params.get("extra") or {}
        if extra:
            payload.update(extra)
        return payload

    def _to_response(self, raw: Any) -> ChatResponse:
        """Convert an OpenAI completion response into our ChatResponse."""
        choice = raw.choices[0]
        text = choice.message.content or ""
        usage = Usage()
        if raw.usage is not None:
            usage = Usage(
                prompt_tokens=raw.usage.prompt_tokens or 0,
                completion_tokens=raw.usage.completion_tokens or 0,
                total_tokens=raw.usage.total_tokens or 0,
            )
        return ChatResponse(
            text=text,
            message=Message(role="assistant", content=text),
            finish_reason=choice.finish_reason,
            usage=usage,
            model=getattr(raw, "model", self.model_name),
            raw=raw,
        )

    @staticmethod
    def _to_chunk(event: Any) -> ChatChunk:
        """Convert one OpenAI stream event into our ChatChunk."""
        delta = ""
        finish_reason = None
        if event.choices:
            choice = event.choices[0]
            delta = choice.delta.content or ""
            finish_reason = choice.finish_reason

        usage = None
        if getattr(event, "usage", None) is not None:
            usage = Usage(
                prompt_tokens=event.usage.prompt_tokens or 0,
                completion_tokens=event.usage.completion_tokens or 0,
                total_tokens=event.usage.total_tokens or 0,
            )
        return ChatChunk(delta=delta, finish_reason=finish_reason, usage=usage)

    def _generate(self, messages: list[Message], params: dict[str, Any]) -> ChatResponse:
        try:
            raw = self._client.chat.completions.create(**self._to_request(messages, params))
        except Exception as exc:
            raise _map_openai_error(exc) from exc
        return self._to_response(raw)

    def _stream(self, messages: list[Message], params: dict[str, Any]) -> Iterator[ChatChunk]:
        try:
            stream = self._client.chat.completions.create(
                stream=True, **self._to_request(messages, params)
            )
            for event in stream:
                yield self._to_chunk(event)
        except Exception as exc:
            raise _map_openai_error(exc) from exc

    async def _agenerate(
        self, messages: list[Message], params: dict[str, Any]
    ) -> ChatResponse:
        try:
            raw = await self._async_client.chat.completions.create(
                **self._to_request(messages, params)
            )
        except Exception as exc:
            raise _map_openai_error(exc) from exc
        return self._to_response(raw)

    async def _astream(
        self, messages: list[Message], params: dict[str, Any]
    ) -> AsyncIterator[ChatChunk]:
        try:
            stream = await self._async_client.chat.completions.create(
                stream=True, **self._to_request(messages, params)
            )
            async for event in stream:
                yield self._to_chunk(event)
        except Exception as exc:
            raise _map_openai_error(exc) from exc

    async def aclose(self) -> None:
        """Close sync and async HTTP clients."""
        self._client.close()
        await self._async_client.close()