from langchain.schema import Document

from preprocess.loader import _split_documents


def _page(text, source="doc.pdf", page=0):
    return Document(page_content=text, metadata={"source": source, "page": page})


def test_split_produces_clean_metadata_rich_chunks():
    long_text = "word " * 1000  # ~5000 chars -> multiple chunks
    chunks = _split_documents([_page(long_text)], chunk_size=500, chunk_overlap=50)
    assert len(chunks) > 1
    first = chunks[0]
    # Standardised metadata keys, unique ids, no synthetic prefix.
    assert set(["doc_id", "source", "source_name", "page", "chunk_index"]).issubset(
        first.metadata
    )
    assert first.metadata["source_name"] == "doc.pdf"
    assert not first.page_content.startswith("This is the content that belongs to")
    ids = [c.metadata["doc_id"] for c in chunks]
    assert len(ids) == len(set(ids))  # ids are unique


def test_split_skips_empty_pages():
    chunks = _split_documents([_page("   "), _page("real content here")], 500, 50)
    assert all(c.page_content.strip() for c in chunks)
    assert len(chunks) == 1
