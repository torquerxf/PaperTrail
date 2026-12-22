"""Provider registry so models are picked by name instead of if/else."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, TypeVar

from papertrail.llm.errors import InvalidRequestError
from papertrail.llm.types import ModelConfig

if TYPE_CHECKING:
    from papertrail.llm.chat.base import BaseChatModel
    from papertrail.llm.embedding.base import BaseEmbeddingModel

T = TypeVar("T")

_CHAT_PROVIDERS: dict[str, type[Any]] = {}
_EMBEDDER_PROVIDERS: dict[str, type[Any]] = {}


def register_chat(name: str) -> Callable[[type[T]], type[T]]:
    """Decorator to register a chat model class under a provider name."""

    def decorator(cls: type[T]) -> type[T]:
        _CHAT_PROVIDERS[name] = cls
        return cls

    return decorator


def register_embedder(name: str) -> Callable[[type[T]], type[T]]:
    """Decorator to register an embedding model class under a provider name."""

    def decorator(cls: type[T]) -> type[T]:
        _EMBEDDER_PROVIDERS[name] = cls
        return cls

    return decorator


def _to_config(spec: str | ModelConfig, **overrides: Any) -> ModelConfig:
    """Turn '<provider>:<model>' or a ModelConfig into a ModelConfig."""
    if isinstance(spec, ModelConfig):
        return spec.model_copy(update=overrides) if overrides else spec
    if ":" not in spec:
        raise InvalidRequestError(
            f"Invalid model spec '{spec}'. Use '<provider>:<model>'."
        )
    provider, model = spec.split(":", 1)
    if not provider or not model:
        raise InvalidRequestError(
            f"Invalid model spec '{spec}'. Both provider and model are required."
        )
    return ModelConfig(provider=provider, model=model, **overrides)


def _build(
    registry: dict[str, type[Any]],
    kind: str,
    spec: str | ModelConfig,
    **overrides: Any,
) -> Any:
    """Look up a provider in a registry and instantiate it."""
    config = _to_config(spec, **overrides)
    cls = registry.get(config.provider)
    if cls is None:
        known = ", ".join(sorted(registry)) or "none"
        raise InvalidRequestError(
            f"Unknown {kind} provider '{config.provider}'. Registered: {known}"
        )
    return cls(config)


def get_chat_model(spec: str | ModelConfig, **overrides: Any) -> BaseChatModel:
    """Build a chat model from '<provider>:<model>' or a ModelConfig."""
    return _build(_CHAT_PROVIDERS, "chat", spec, **overrides)


def get_embedder(spec: str | ModelConfig, **overrides: Any) -> BaseEmbeddingModel:
    """Build an embedding model from '<provider>:<model>' or a ModelConfig."""
    return _build(_EMBEDDER_PROVIDERS, "embedding", spec, **overrides)