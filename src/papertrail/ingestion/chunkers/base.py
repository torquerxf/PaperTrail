from abc import ABC, abstractmethod
from typing import ClassVar

from papertrail.ingestion.models import ParsedDocument, RawChunk
from papertrail.ingestion.registry import Registry


class BaseChunker(ABC):
    """Interface every chunker implements: parsed pages in, ordered chunks out."""

    name: ClassVar[str]

    @abstractmethod
    def chunk(self, document: ParsedDocument) -> list[RawChunk]: ...


chunker_registry: Registry[BaseChunker] = Registry("chunker")
