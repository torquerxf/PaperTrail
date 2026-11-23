from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar

from papertrail.ingestion.models import ParsedDocument
from papertrail.ingestion.registry import Registry


class ParserError(Exception):
    """Raised when a file cannot be parsed."""


class BaseParser(ABC):
    """Interface every parser implements.

    A parser reads one file and returns its pages as cleaned text, plus any
    metadata it can detect from the layout. It does not chunk, hash or store.
    """

    name: ClassVar[str]

    @abstractmethod
    def parse(self, path: Path) -> ParsedDocument: ...


parser_registry: Registry[BaseParser] = Registry("parser")
