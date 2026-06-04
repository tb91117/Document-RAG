import pytest

from engine.retrievers import BM25Retriever, tokenize


def test_tokenize_lowercases_and_splits():
    assert tokenize("MIL-STD 129R!") == ["mil", "std", "129r"]


def test_bm25_ranks_lexical_match_first():
    r = BM25Retriever(
        doc_ids=["d1", "d2", "d3"],
        texts=[
            "the quick brown fox",
            "packaging and marking standard requirements",
            "a completely unrelated sentence about cooking",
        ],
    )
    hits = r.search("packaging standard", n=3)
    assert hits, "expected at least one lexical hit"
    assert hits[0][0] == "d2"


def test_bm25_drops_zero_score_docs():
    r = BM25Retriever(["d1"], ["nothing relevant here"])
    assert r.search("xyzzy", n=5) == []


def test_bm25_empty_corpus_is_safe():
    r = BM25Retriever([], [])
    assert len(r) == 0
    assert r.search("anything", n=5) == []


def test_bm25_length_mismatch_raises():
    with pytest.raises(ValueError):
        BM25Retriever(["only-one-id"], ["text a", "text b"])
