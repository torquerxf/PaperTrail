"""Embedding model wrappers."""

from papertrail.llm.embedding.base import BaseEmbeddingModel
from papertrail.llm.embedding.openai_compat import OpenAICompatEmbeddingModel

__all__ = ["BaseEmbeddingModel", "OpenAICompatEmbeddingModel"]