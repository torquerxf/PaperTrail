"""Naive sliding-window chunker that keeps page numbers.

Pages are joined into one text; windows of `chunk_size` characters are cut,
preferring a paragraph break, then a sentence end, then any whitespace in the
last 20% of the window. Consecutive chunks overlap by about `chunk_overlap`
characters. Each chunk records the pages it spans, for citations.
"""

from papertrail.ingestion.chunkers.base import BaseChunker, chunker_registry
from papertrail.ingestion.models import ParsedDocument, RawChunk

PAGE_SEPARATOR = "\n\n"
BREAK_SEARCH_RATIO = 0.8


@chunker_registry.register("fixed_size")
class FixedSizeChunker(BaseChunker):
    def __init__(self, chunk_size: int = 2000, chunk_overlap: int = 200):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk(self, document: ParsedDocument) -> list[RawChunk]:
        text, page_spans = self._join_pages(document)
        chunks: list[RawChunk] = []
        start = 0
        while start < len(text):
            end = self._find_end(text, start)
            piece = text[start:end]
            stripped = piece.strip()
            if stripped:
                lead = len(piece) - len(piece.lstrip())
                s, e = start + lead, start + lead + len(stripped)
                pages = [n for ps, pe, n in page_spans if ps < e and pe > s]
                chunks.append(RawChunk(chunk_index=len(chunks), text=stripped,
                                       page_start=pages[0], page_end=pages[-1]))
            if end >= len(text):
                break
            start = self._next_start(text, start, end)
        return chunks

    @staticmethod
    def _join_pages(document: ParsedDocument) -> tuple[str, list[tuple[int, int, int]]]:
        """Concatenate non-empty pages; return the text and (start, end, page_number) spans."""
        parts: list[str] = []
        spans: list[tuple[int, int, int]] = []
        pos = 0
        for page in document.pages:
            if not page.text.strip():
                continue
            if parts:
                parts.append(PAGE_SEPARATOR)
                pos += len(PAGE_SEPARATOR)
            spans.append((pos, pos + len(page.text), page.page_number))
            parts.append(page.text)
            pos += len(page.text)
        return "".join(parts), spans

    def _find_end(self, text: str, start: int) -> int:
        end = min(start + self.chunk_size, len(text))
        if end == len(text):
            return end
        search_from = start + int(self.chunk_size * BREAK_SEARCH_RATIO)
        window = text[search_from:end]
        for marker in ("\n\n", ". ", " "):
            idx = window.rfind(marker)
            if idx != -1:
                return search_from + idx + len(marker)
        return end  # no break found: hard cut

    def _next_start(self, text: str, start: int, end: int) -> int:
        """Step back by the overlap, then move forward to a word boundary."""
        new_start = max(end - self.chunk_overlap, start + 1)
        while new_start < end and not text[new_start - 1].isspace():
            new_start += 1
        return new_start
