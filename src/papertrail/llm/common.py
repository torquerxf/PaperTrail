"""Shared retry and structured logging helpers for all wrappers."""

import asyncio
import json
import logging
import random
import time
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

from papertrail.llm.errors import LLMError
from papertrail.llm.types import Usage

logger = logging.getLogger("papertrail.llm")
T = TypeVar("T")


def backoff_delay(
    attempt: int,
    retry_after: float | None = None,
    base: float = 0.5,
    max_delay: float = 30.0,
) -> float:
    """Calculate wait time before the next retry."""
    if retry_after is not None:
        return max(0.0, retry_after)
    return min(max_delay, base * (2**attempt)) * random.uniform(0.5, 1.0)


def run_with_retry(fn: Callable[[], T], max_retries: int) -> tuple[T, int]:
    """Run a sync function with retries for retryable LLMErrors."""
    for attempt in range(max_retries + 1):
        try:
            return fn(), attempt
        except LLMError as exc:
            if not exc.retryable or attempt >= max_retries:
                raise
            retry_after = getattr(exc, "retry_after", None)
            time.sleep(backoff_delay(attempt, retry_after))
    raise AssertionError("Unreachable")  # pragma: no cover


async def arun_with_retry(
    fn: Callable[[], Awaitable[T]], max_retries: int
) -> tuple[T, int]:
    """Run an async function with retries for retryable LLMErrors."""
    for attempt in range(max_retries + 1):
        try:
            return await fn(), attempt
        except LLMError as exc:
            if not exc.retryable or attempt >= max_retries:
                raise
            retry_after = getattr(exc, "retry_after", None)
            await asyncio.sleep(backoff_delay(attempt, retry_after))
    raise AssertionError("Unreachable")  # pragma: no cover


def log_call(
    *,
    provider: str,
    model: str,
    latency_ms: float,
    usage: Usage | None = None,
    finish_reason: str | None = None,
    retries: int = 0,
    error: Exception | None = None,
    log_prompts: bool = False,
    debug_payload: Any = None,
) -> None:
    """Log one structured line per call (no keys ever, no prompts at INFO)."""
    record: dict[str, Any] = {
        "provider": provider,
        "model": model,
        "latency_ms": round(latency_ms, 1),
        "retries": retries,
        "finish_reason": finish_reason,
    }
    if usage is not None:
        record["prompt_tokens"] = usage.prompt_tokens
        record["completion_tokens"] = usage.completion_tokens
        record["total_tokens"] = usage.total_tokens
    if error is not None:
        record["error"] = type(error).__name__
    logger.info(json.dumps(record))

    if log_prompts and debug_payload is not None and logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            json.dumps(
                {"provider": provider, "model": model, "payload": debug_payload},
                default=str,
            )
        )