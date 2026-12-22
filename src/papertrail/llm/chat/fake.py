"""Offline fake chat model for fast, free local tests."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from papertrail.llm.chat.base import BaseChatModel
from papertrail.llm.registry import register_chat
from papertrail.llm.types import (
    Capabilities,
    ChatChunk,
    ChatResponse,
    Message,
    ModelConfig,
    Usage,
)


@register_chat("fake")
class FakeChatModel(BaseChatModel):
    """Returns scripted replies without making any network calls."""

    capabilities = Capabilities(
        streaming=True,
        json_mode=False,
        tool_calls=False,
        vision=False,
        max_context=16_000,
    )

    def __init__(self, config: ModelConfig, *, log_prompts: bool = False) -> None:
        super().__init__(config, log_prompts=log_prompts)
        self._replies: list[str] = list(config.extra.get("responses", []))
        self._index = 0

    def _next_reply(self, messages: list[Message]) -> str:
        if self._replies:
            reply = self._replies[self._index % len(self._replies)]
            self._index += 1
            return reply
        last = messages[-1].content if messages else ""
        return f"Fake reply to: {last}"

    def _generate(self, messages: list[Message], params: dict[str, Any]) -> ChatResponse:
        text = self._next_reply(messages)
        prompt_tokens = self.count_tokens(messages)
        completion_tokens = self.count_tokens(text)
        return ChatResponse(
            text=text,
            message=Message(role="assistant", content=text),
            finish_reason="stop",
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
            model=self.model_name,
            raw={"fake": True},
        )

    def _stream(self, messages: list[Message], params: dict[str, Any]) -> Iterator[ChatChunk]:
        text = self._next_reply(messages)
        words = text.split(" ")
        for i, word in enumerate(words):
            piece = word if i == 0 else f" {word}"
            yield ChatChunk(delta=piece)

        prompt_tokens = self.count_tokens(messages)
        completion_tokens = self.count_tokens(text)
        yield ChatChunk(
            delta="",
            finish_reason="stop",
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
        )