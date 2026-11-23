"""Parser-independent metadata helpers: file identity, title fallback, abstract."""

import hashlib
import re
from pathlib import Path

from papertrail.ingestion.models import ParsedDocument

HASH_BLOCK_SIZE = 1024 * 1024
ABSTRACT_PAGES = 2
ABSTRACT_MAX_CHARS = 3000

_ABSTRACT_START = re.compile(r"^\s*abstract\b[\s.:—–-]*", re.IGNORECASE)
_SECTION_STOP = re.compile(
    r"^\s*(keywords?\b|index terms\b|(1|i)\.?\s+introduction\b|introduction\b)",
    re.IGNORECASE,
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(HASH_BLOCK_SIZE), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_title(parsed: ParsedDocument, filename: str) -> str:
    """Layout-detected title, else the embedded PDF title, else the filename."""
    if parsed.title:
        return parsed.title
    embedded = parsed.pdf_metadata.get("title", "").strip()
    if len(embedded.split()) >= 3:  # skip junk like "Microsoft Word - draft"
        return embedded
    return Path(filename).stem.replace("_", " ").replace("-", " ").strip() or filename


def extract_abstract(parsed: ParsedDocument) -> str | None:
    """Text after an "Abstract" heading on the first pages, up to the next section."""
    paragraphs = [p for page in parsed.pages[:ABSTRACT_PAGES] for p in page.text.split("\n\n")]
    for i, paragraph in enumerate(paragraphs):
        match = _ABSTRACT_START.match(paragraph)
        if not match:
            continue
        collected = [paragraph[match.end():].strip()]
        for following in paragraphs[i + 1:]:
            if _SECTION_STOP.match(following) or sum(map(len, collected)) >= ABSTRACT_MAX_CHARS:
                break
            collected.append(following.strip())
        abstract = " ".join(part for part in collected if part)[:ABSTRACT_MAX_CHARS].strip()
        return abstract or None
    return None
