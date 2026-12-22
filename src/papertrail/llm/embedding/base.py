"""Abstract base class for all embedding model providers."""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod

from papertrail.llm.common import arun_with_retry, log_call, run_with_retry
from papertrail.llm.types import ModelConfig


class BaseEmbeddingModel(ABC):
    """Provider-agnostic embedding model interface."""

    max_batch_size: int = 100
    _max_input_tokens: int = 8191

    def __init__(self, config: ModelConfig, *, log_prompts: bool = False) -> None:
        """Initialize the embedder from a ModelConfig."""
        self.config = config
        self._log_prompts = log_prompts

    @property
    def provider(self) -> str:
        """Name of the registered provider."""
        return self.config.provider

    @property
    def model_name(self) -> str:
        """Name of the underlying embedding model."""
        return self.config.model

    @property
    def max_input_tokens(self) -> int:
        """Maximum tokens accepted per input string."""
        return int(self.config.extra.get("max_input_tokens", self._max_input_tokens))

    @property
    @abstractmethod
    def dimensions(self) -> int:
        """Vector length returned by this model (needed by the vector DB)."""

    # ---- Public methods ----

    def embed_query(self, text: str) -> list[float]:
        """Embed a single search query."""
        start = time.perf_counter()
        try:
            vector, retries = run_with_retry(
                lambda: self._embed_query(text),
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

        log_call(
            provider=self.provider,
            model=self.model_name,
            latency_ms=(time.perf_counter() - start) * 1000,
            retries=retries,
            log_prompts=self._log_prompts,
            debug_payload={"query_len": len(text)},
        )
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed documents in batches while preserving exact input order."""
        if not texts:
            return []

        batch_size = max(1, int(self.config.extra.get("max_batch_size", self.max_batch_size)))
        start = time.perf_counter()
        vectors: list[list[float]] = []
        total_retries = 0

        try:
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                batch_vectors, retries = run_with_retry(
                    lambda b=batch: self._embed_batch(b),
                    self.config.max_retries,
                )
                vectors.extend(batch_vectors)
                total_retries += retries
        except Exception as exc:
            log_call(
                provider=self.provider,
                model=self.model_name,
                latency_ms=(time.perf_counter() - start) * 1000,
                retries=total_retries,
                error=exc,
            )
            raise

        log_call(
            provider=self.provider,
            model=self.model_name,
            latency_ms=(time.perf_counter() - start) * 1000,
            retries=total_retries,
            log_prompts=self._log_prompts,
            debug_payload={"doc_count": len(texts)},
        )
        return vectors

    async def aembed_query(self, text: str) -> list[float]:
        """Async version of embed_query()."""
        start = time.perf_counter()
        try:
            vector, retries = await arun_with_retry(
                lambda: self._aembed_query(text),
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

        log_call(
            provider=self.provider,
            model=self.model_name,
            latency_ms=(time.perf_counter() - start) * 1000,
            retries=retries,
            log_prompts=self._log_prompts,
            debug_payload={"query_len": len(text)},
        )
        return vector

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        """Async version of embed_documents()."""
        if not texts:
            return []

        batch_size = max(1, int(self.config.extra.get("max_batch_size", self.max_batch_size)))
        start = time.perf_counter()
        vectors: list[list[float]] = []
        total_retries = 0

        try:
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                batch_vectors, retries = await arun_with_retry(
                    lambda b=batch: self._aembed_batch(b),
                    self.config.max_retries,
                )
                vectors.extend(batch_vectors)
                total_retries += retries
        except Exception as exc:
            log_call(
                provider=self.provider,
                model=self.model_name,
                latency_ms=(time.perf_counter() - start) * 1000,
                retries=total_retries,
                error=exc,
            )
            raise

        log_call(
            provider=self.provider,
            model=self.model_name,
            latency_ms=(time.perf_counter() - start) * 1000,
            retries=total_retries,
            log_prompts=self._log_prompts,
            debug_payload={"doc_count": len(texts)},
        )
        return vectors

    async def aclose(self) -> None:
        """Close underlying network clients (override in providers if needed)."""

    async def __aenter__(self) -> BaseEmbeddingModel:
        """Support 'async with embedder:' usage."""
        return self

    async def __aexit__(self, *_: object) -> None:
        """Close clients automatically when exiting 'async with'."""
        await self.aclose()

    # ---- Provider hooks ----

    @abstractmethod
    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Provider hook: embed a batch of document strings."""

    def _embed_query(self, text: str) -> list[float]:
        """Provider hook: embed one query (override if model needs a query prefix)."""
        return self._embed_batch([text])[0]

    async def _aembed_batch(self, texts: list[str]) -> list[list[float]]:
        """Optional async hook; defaults to running _embed_batch in a worker thread."""
        return await asyncio.to_thread(self._embed_batch, texts)

    async def _aembed_query(self, text: str) -> list[float]:
        """Optional async hook; defaults to running _embed_query in a worker thread."""
        return await asyncio.to_thread(self._embed_query, text)