"""Chunkers. Importing this package registers every built-in chunker.

To add a chunker: create a module here with a `BaseChunker` subclass decorated
with `@chunker_registry.register("<name>")`, import it below, and set
PAPERTRAIL_CHUNKER=<name>.
"""

from papertrail.ingestion.chunkers import fixed_size  # noqa: F401
from papertrail.ingestion.chunkers.base import BaseChunker, chunker_registry

__all__ = ["BaseChunker", "chunker_registry"]
