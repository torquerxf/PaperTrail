"""Data contracts shared by every parser, chunker and the pipeline.

Parsers produce a `ParsedDocument`, chunkers turn it into `RawChunk`s, and the
pipeline combines both into a `ProcessedDocument`. Any new parser or chunker
only has to honour these models.
"""

import uuid
from datetime import datetime

from pydantic import BaseModel, Field


class ParsedPage(BaseModel):
    page_number: int = Field(..., ge=1, description="1-indexed page number")
    text: str = Field(..., description="Cleaned text of the page; paragraphs separated by blank lines")


class ParsedDocument(BaseModel):
    """Output of a parser: the content plus whatever metadata the parser could find."""

    parser: str
    pages: list[ParsedPage]
    title: str | None = Field(None, description="Title detected from the document layout, if any")
    pdf_metadata: dict[str, str] = Field(default_factory=dict, description="Raw embedded PDF fields; often unreliable")

    @property
    def page_count(self) -> int:
        return len(self.pages)


class RawChunk(BaseModel):
    """Output of a chunker, before document/tenant ids are attached."""

    chunk_index: int
    text: str
    page_start: int
    page_end: int

    @property
    def char_count(self) -> int:
        return len(self.text)


class Chunk(BaseModel):
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    tenant_id: uuid.UUID
    chunk_index: int
    text: str
    page_start: int
    page_end: int
    char_count: int


class DocumentMetadata(BaseModel):
    document_id: uuid.UUID
    tenant_id: uuid.UUID
    filename: str
    sha256: str
    size_bytes: int
    page_count: int
    title: str
    abstract: str | None = None
    authors: list[str] = Field(default_factory=list, description="Not extracted yet")
    year: int | None = Field(None, description="Not extracted yet")
    pdf_metadata: dict[str, str] = Field(default_factory=dict)
    parser: str
    chunker: str
    chunk_count: int
    processed_at: datetime


class ProcessedDocument(BaseModel):
    metadata: DocumentMetadata
    chunks: list[Chunk]
