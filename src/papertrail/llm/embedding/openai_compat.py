"""OpenAI-compatible embedding provider (OpenRouter, OpenAI, Ollama, vLLM)."""

from __future__ import annotations

from typing import Any

import openai

from papertrail.llm.embedding.base import BaseEmbeddingModel
from papertrail.llm.errors import (
    AuthenticationError,
    ContextLengthExceededError,
    InvalidRequestError,
    LLMError,
    ProviderUnavailableError,
    RateLimitError,
)
from papertrail.llm.registry import register_embedder
from papertrail.llm.types import ModelConfig

_KNOWN_DIMENSIONS: dict[str, int] = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
    "openai/text-embedding-3-small": 1536,
    "openai/text-embedding-3-large": 3072,
    "nomic-embed-text": 768,
}
_INTERNAL_EXTRA_KEYS = {"dimensions", "max_batch_size", "max_input_tokens"}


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
        return InvalidRequestError(str(exc))

    if isinstance(exc, openai.APIStatusError):
        if exc.status_code >= 500:
            return ProviderUnavailableError(str(exc))
        return InvalidRequestError(str(exc))

    return ProviderUnavailableError(str(exc))


@register_embedder("openai_compat")
class OpenAICompatEmbeddingModel(BaseEmbeddingModel):
    """Embedding wrapper for any OpenAI-compatible /embeddings endpoint."""

    def __init__(self, config: ModelConfig, *, log_prompts: bool = False) -> None:
        super().__init__(config, log_prompts=log_prompts)
        if not config.api_key:
            raise AuthenticationError("Missing api_key in ModelConfig.")

        dims = config.extra.get("dimensions") or _KNOWN_DIMENSIONS.get(config.model)
        if dims is None:
            raise InvalidRequestError(
                f"Unknown dimensions for '{config.model}'. "
                "Pass extra={'dimensions': <int>} in ModelConfig."
            )
        self._dimensions = int(dims)

        client_kwargs: dict[str, Any] = {
            "api_key": config.api_key,
            "base_url": config.base_url,
            "timeout": config.timeout,
            "max_retries": 0,
        }
        self._client = openai.OpenAI(**client_kwargs)
        self._async_client = openai.AsyncOpenAI(**client_kwargs)

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def _request_kwargs(self, texts: list[str]) -> dict[str, Any]:
        """Build payload for /embeddings without leaking wrapper-only extra keys."""
        extra_passthrough = {
            k: v for k, v in self.config.extra.items() if k not in _INTERNAL_EXTRA_KEYS
        }
        return {"model": self.model_name, "input": texts, **extra_passthrough}

    @staticmethod
    def _extract_vectors(raw: Any) -> list[list[float]]:
        """Sort API response items by index so vector order matches input order."""
        return [item.embedding for item in sorted(raw.data, key=lambda x: x.index)]

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        try:
            raw = self._client.embeddings.create(**self._request_kwargs(texts))
        except Exception as exc:
            raise _map_openai_error(exc) from exc
        return self._extract_vectors(raw)

    async def _aembed_batch(self, texts: list[str]) -> list[list[float]]:
        try:
            raw = await self._async_client.embeddings.create(**self._request_kwargs(texts))
        except Exception as exc:
            raise _map_openai_error(exc) from exc
        return self._extract_vectors(raw)

    async def aclose(self) -> None:
        """Close sync and async HTTP clients."""
        self._client.close()
        await self._async_client.close()