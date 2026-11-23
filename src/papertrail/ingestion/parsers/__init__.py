"""Parsers. Importing this package registers every built-in parser.

To add a parser: create a module here with a `BaseParser` subclass decorated
with `@parser_registry.register("<name>")`, import it below, and set
PAPERTRAIL_PARSER=<name>.
"""

from papertrail.ingestion.parsers import pymupdf_parser  # noqa: F401
from papertrail.ingestion.parsers.base import BaseParser, ParserError, parser_registry

__all__ = ["BaseParser", "ParserError", "parser_registry"]
