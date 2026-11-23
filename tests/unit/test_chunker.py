import pytest

from papertrail.ingestion.chunkers.fixed_size import FixedSizeChunker
from papertrail.ingestion.models import ParsedDocument, ParsedPage


def make_doc(*texts: str) -> ParsedDocument:
    return ParsedDocument(
        parser="test", pages=[ParsedPage(page_number=i, text=t) for i, t in enumerate(texts, start=1)]
    )


def test_chunks_respect_size_and_cover_all_words():
    words = [f"word{i}" for i in range(2000)]
    doc = make_doc(" ".join(words[:1000]), " ".join(words[1000:]))
    chunks = FixedSizeChunker(chunk_size=500, chunk_overlap=50).chunk(doc)

    assert all(c.char_count <= 500 for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    seen = {w for c in chunks for w in c.text.split()}
    assert seen == set(words)  # nothing dropped, no word cut in half


def test_consecutive_chunks_overlap():
    doc = make_doc(" ".join(f"w{i}" for i in range(1000)))
    chunks = FixedSizeChunker(chunk_size=300, chunk_overlap=60).chunk(doc)
    for a, b in zip(chunks, chunks[1:]):
        assert set(a.text.split()[-3:]) & set(b.text.split()[:15])


def test_page_numbers_tracked_across_boundaries():
    doc = make_doc("alpha " * 100, "", "beta " * 100)  # page 2 is empty
    chunks = FixedSizeChunker(chunk_size=400, chunk_overlap=0).chunk(doc)

    assert chunks[0].page_start == 1
    assert chunks[-1].page_end == 3
    spanning = [c for c in chunks if c.page_start != c.page_end]
    assert spanning and all((c.page_start, c.page_end) == (1, 3) for c in spanning)
    for c in chunks:
        if "alpha" not in c.text:
            assert c.page_start == 3


def test_empty_document_gives_no_chunks():
    assert FixedSizeChunker().chunk(make_doc("", "   ")) == []


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, -1)])
def test_invalid_settings_rejected(size, overlap):
    with pytest.raises(ValueError):
        FixedSizeChunker(chunk_size=size, chunk_overlap=overlap)
