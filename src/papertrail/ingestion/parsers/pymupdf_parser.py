"""Naive PyMuPDF parser.

- Extracts text block by block in the PDF's content order, with
  line-break hyphenation removed by PyMuPDF.
- Drops running headers/footers: blocks in the top or bottom margin whose
  text (digits ignored) repeats on most pages, e.g. journal names and page numbers.
- Detects the title from font sizes on page 1.

It does not handle tables, figures, equations or reading order in unusual
layouts; those are jobs for a layout-aware parser later.
"""

import logging
import re
from collections import Counter
from pathlib import Path

import pymupdf

from papertrail.ingestion.models import ParsedDocument, ParsedPage
from papertrail.ingestion.parsers.base import BaseParser, ParserError, parser_registry

logger = logging.getLogger(__name__)

TEXT_FLAGS = pymupdf.TEXTFLAGS_TEXT | pymupdf.TEXT_DEHYPHENATE

MARGIN_RATIO = 0.08          # top/bottom share of the page treated as header/footer zone
REPEAT_RATIO = 0.5           # a margin block repeating on at least this share of pages is dropped
MIN_PAGES_FOR_REPEATS = 3    # too few pages to tell what repeats

TITLE_MIN_CHARS = 15
TITLE_MIN_WORDS = 3
TITLE_SIZE_TOLERANCE = 0.5
TITLE_ZONE_RATIO = 0.5       # title must start in the top half of page 1
_ARXIV_STAMP = re.compile(r"^arxiv:\s*\d", re.IGNORECASE)


def _normalize_block(text: str) -> str:
    """Collapse a block's internal line breaks into spaces."""
    return re.sub(r"\s+", " ", text).strip()


def _repeat_key(text: str) -> str:
    """Key for spotting repeated headers/footers: digits ignored, so page numbers match."""
    return re.sub(r"\d+", "#", text.lower())


@parser_registry.register("pymupdf")
class PyMuPDFParser(BaseParser):
    def parse(self, path: Path) -> ParsedDocument:
        try:
            doc = pymupdf.open(path)
        except Exception as exc:  # pymupdf raises several error types
            logger.warning("PyMuPDF could not open %s: %s", path, exc)
            raise ParserError("The file could not be read as a PDF") from exc

        with doc:
            if doc.is_encrypted:
                raise ParserError("The PDF is encrypted")

            page_blocks = [self._page_blocks(page) for page in doc]
            repeated = self._repeated_margin_keys(page_blocks)

            pages = []
            for number, blocks in enumerate(page_blocks, start=1):
                kept = [text for text, in_margin in blocks if not (in_margin and _repeat_key(text) in repeated)]
                pages.append(ParsedPage(page_number=number, text="\n\n".join(kept)))

            title = self._detect_title(doc[0]) if doc.page_count else None
            pdf_metadata = {k: v for k, v in (doc.metadata or {}).items() if isinstance(v, str) and v.strip()}

        logger.info("Parsed %s: %d pages, %d repeated header/footer patterns removed",
                    path.name, len(pages), len(repeated))
        return ParsedDocument(parser=self.name, pages=pages, title=title, pdf_metadata=pdf_metadata)

    @staticmethod
    def _page_blocks(page: pymupdf.Page) -> list[tuple[str, bool]]:
        """Text blocks of a page as (text, is_in_header_or_footer_zone)."""
        height = page.rect.height
        top, bottom = height * MARGIN_RATIO, height * (1 - MARGIN_RATIO)
        blocks = []
        for x0, y0, x1, y1, text, _no, block_type in page.get_text("blocks", flags=TEXT_FLAGS):
            if block_type != 0:  # 1 = image block
                continue
            text = _normalize_block(text)
            if text:
                blocks.append((text, y1 <= top or y0 >= bottom))
        return blocks

    @staticmethod
    def _repeated_margin_keys(page_blocks: list[list[tuple[str, bool]]]) -> set[str]:
        page_count = len(page_blocks)
        if page_count < MIN_PAGES_FOR_REPEATS:
            return set()
        counts: Counter[str] = Counter()
        for blocks in page_blocks:
            counts.update({_repeat_key(text) for text, in_margin in blocks if in_margin})
        threshold = max(2, page_count * REPEAT_RATIO)
        return {key for key, count in counts.items() if count >= threshold}

    @staticmethod
    def _detect_title(page: pymupdf.Page) -> str | None:
        """Largest-font horizontal text in the top half of page 1.

        Short labels such as "Research paper" or "Preprint" and arXiv margin
        stamps are skipped, so the next-largest qualifying text wins.
        """
        zone = page.rect.height * TITLE_ZONE_RATIO
        lines: list[tuple[float, str]] = []
        for block in page.get_text("dict", flags=TEXT_FLAGS)["blocks"]:
            for line in block.get("lines", []):
                if line["bbox"][1] > zone or tuple(round(d) for d in line["dir"]) != (1, 0):
                    continue
                text = " ".join(span["text"] for span in line["spans"]).strip()
                if text and not _ARXIV_STAMP.match(text):
                    lines.append((max(span["size"] for span in line["spans"]), text))

        for size in sorted({round(s, 1) for s, _ in lines}, reverse=True):
            group = [t for s, t in lines if abs(s - size) <= TITLE_SIZE_TOLERANCE]
            candidate = _normalize_block(" ".join(group))
            if len(candidate) >= TITLE_MIN_CHARS and len(candidate.split()) >= TITLE_MIN_WORDS:
                return candidate
        return None
