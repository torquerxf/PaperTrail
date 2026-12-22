"""Public exports for PaperTrail model wrappers."""

from papertrail.llm import chat as _chat  # noqa: F401 (registers chat providers)
from papertrail.llm import embedding as _embedding  # noqa: F401 (registers embedders)
from papertrail.llm.chat.base import BaseChatModel
from papertrail.llm.embedding.base import BaseEmbeddingModel
from papertrail.llm.errors import (
    AuthenticationError,
    ContentFilterError,
    ContextLengthExceededError,
    InvalidRequestError,
    LLMError,
    ProviderUnavailableError,
    RateLimitError,
    UnsupportedFeatureError,
)
from papertrail.llm.registry import (
    get_chat_model,
    get_embedder,
    register_chat,
    register_embedder,
)
from papertrail.llm.types import (
    Capabilities,
    ChatChunk,
    ChatResponse,
    Message,
    ModelConfig,
    Usage,
)

__all__ = [
    "AuthenticationError",
    "BaseChatModel",
    "BaseEmbeddingModel",
    "Capabilities",
    "ChatChunk",
    "ChatResponse",
    "ContentFilterError",
    "ContextLengthExceededError",
    "InvalidRequestError",
    "LLMError",
    "Message",
    "ModelConfig",
    "ProviderUnavailableError",
    "RateLimitError",
    "UnsupportedFeatureError",
    "Usage",
    "get_chat_model",
    "get_embedder",
    "register_chat",
    "register_embedder",
]