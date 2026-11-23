"""Ingestion entry point: file -> parse -> metadata -> chunks.

`IngestionPipeline` is the one place that wires the steps together. Parsers
and chunkers are injected, so swapping either is a config change.
"""

import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path

from papertrail.core.config import Settings
from papertrail.ingestion.chunkers import BaseChunker, chunker_registry
from papertrail.ingestion.metadata import extract_abstract, resolve_title, sha256_file
from papertrail.ingestion.models import Chunk, DocumentMetadata, ProcessedDocument
from papertrail.ingestion.parsers import BaseParser, parser_registry

logger = logging.getLogger(__name__)


class IngestionPipeline:
    def __init__(self, parser: BaseParser, chunker: BaseChunker):
        self.parser = parser
        self.chunker = chunker

    @classmethod
    def from_settings(cls, settings: Settings) -> "IngestionPipeline":
        parser = parser_registry.create(settings.parser)
        chunker = chunker_registry.create(
            settings.chunker, chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
        )
        return cls(parser, chunker)

    def run(
        self,
        pdf_path: Path,
        *,
        tenant_id: uuid.UUID,
        document_id: uuid.UUID | None = None,
        filename: str | None = None,
    ) -> ProcessedDocument:
        pdf_path = Path(pdf_path)
        document_id = document_id or uuid.uuid4()
        filename = filename or pdf_path.name

        parsed = self.parser.parse(pdf_path)
        raw_chunks = self.chunker.chunk(parsed)

        chunks = [
            Chunk(
                chunk_id=uuid.uuid5(document_id, f"{self.chunker.name}:{raw.chunk_index}"),
                document_id=document_id,
                tenant_id=tenant_id,
                chunk_index=raw.chunk_index,
                text=raw.text,
                page_start=raw.page_start,
                page_end=raw.page_end,
                char_count=raw.char_count,
            )
            for raw in raw_chunks
        ]

        metadata = DocumentMetadata(
            document_id=document_id,
            tenant_id=tenant_id,
            filename=filename,
            sha256=sha256_file(pdf_path),
            size_bytes=pdf_path.stat().st_size,
            page_count=parsed.page_count,
            title=resolve_title(parsed, filename),
            abstract=extract_abstract(parsed),
            pdf_metadata=parsed.pdf_metadata,
            parser=self.parser.name,
            chunker=self.chunker.name,
            chunk_count=len(chunks),
            processed_at=datetime.now(timezone.utc),
        )
        logger.info("Processed %s: %d pages, %d chunks", filename, metadata.page_count, len(chunks))
        return ProcessedDocument(metadata=metadata, chunks=chunks)
