"""Sparse (lexical) retrieval over chunk text using BM25.

Why BM25 and not the original MinHash-over-LLM-keywords approach:
  * No LLM call at ingest OR query time -> dramatically faster and cheaper.
  * Language/domain agnostic -> fits a general "chat with your docs" tool.
  * A proven, well-understood lexical baseline (term-frequency aware, unlike
    Jaccard over keyword *sets*) that complements dense/semantic retrieval.

The dense side is handled by Chroma directly in ``RAGEngine``; here we only
own the lexical index. Both feed Reciprocal Rank Fusion (see ``fusion.py``).
"""
import re
from typing import List, Sequence, Tuple

from rank_bm25 import BM25Okapi

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Retriever:
    """In-memory BM25 index keyed by stable document ids."""

    def __init__(self, doc_ids: Sequence[str], texts: Sequence[str]):
        if len(doc_ids) != len(texts):
            raise ValueError("doc_ids and texts must be the same length")
        self.doc_ids = list(doc_ids)
        self._corpus_tokens = [tokenize(t) for t in texts]
        # BM25Okapi requires a non-empty corpus.
        self._bm25 = BM25Okapi(self._corpus_tokens) if self._corpus_tokens else None

    def __len__(self) -> int:
        return len(self.doc_ids)

    def search(self, query: str, n: int) -> List[Tuple[str, float]]:
        """Return up to ``n`` ``(doc_id, score)`` pairs, best first.

        Documents with a non-positive BM25 score (no lexical overlap) are
        dropped so they never pollute fusion.
        """
        if self._bm25 is None or n <= 0:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        scores = self._bm25.get_scores(query_tokens)
        ranked = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )
        results: List[Tuple[str, float]] = []
        for i in ranked[:n]:
            if scores[i] <= 0:
                break
            results.append((self.doc_ids[i], float(scores[i])))
        return results
