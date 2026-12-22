"""Shared Pydantic v2 types used across all model wrappers."""

from typing import Any, Literal

from pydantic import BaseModel, Field

Role = Literal["system", "user", "assistant", "tool"]


class Message(BaseModel):
    """A single chat message."""

    role: Role
    content: str
    name: str | None = None


class Usage(BaseModel):
    """Token usage returned by a provider."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class Capabilities(BaseModel):
    """Features supported by a model class."""

    streaming: bool = False
    json_mode: bool = False
    tool_calls: bool = False
    vision: bool = False
    max_context: int | None = None


class ChatResponse(BaseModel):
    """Standard chat reply returned by every provider."""

    text: str
    message: Message
    finish_reason: str | None = None
    usage: Usage = Field(default_factory=Usage)
    model: str
    latency_ms: float = 0.0
    raw: Any = None  # Debugging only; app code must not read this


class ChatChunk(BaseModel):
    """One streamed piece of a chat response."""

    delta: str = ""
    finish_reason: str | None = None
    usage: Usage | None = None


class ModelConfig(BaseModel):
    """Settings needed to build any chat or embedding model."""

    provider: str
    model: str
    api_key: str | None = Field(default=None, repr=False)
    base_url: str | None = None
    timeout: float = 30.0
    max_retries: int = 2
    default_params: dict[str, Any] = Field(default_factory=dict)
    extra: dict[str, Any] = Field(default_factory=dict)