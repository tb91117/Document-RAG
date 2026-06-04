"""Reciprocal Rank Fusion (RRF).

This replaces the original weighted-sum fusion, which summed a Chroma cosine
*distance* (lower = better) with a Jaccard *similarity* (higher = better) and
sorted descending — mixing two incompatible scales AND directions, so it could
surface the least-relevant dense hits.

RRF sidesteps the problem entirely: it ignores raw scores and fuses by *rank*.
Each document scores ``sum(1 / (k + rank))`` across the retrievers that
returned it (rank is 0-based). It is scale-free, needs no normalisation, and is
the standard, well-cited choice (Cormack et al., 2009). ``k`` damps the
influence of very high ranks; 60 is the conventional default.
"""
from collections import defaultdict
from typing import List, Sequence, Tuple


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[str]],
    k: int = 60,
    top_n: int | None = None,
) -> List[Tuple[str, float]]:
    """Fuse several ranked lists of document ids into one.

    Args:
        ranked_lists: each inner sequence is doc ids ordered best-first.
        k: RRF damping constant.
        top_n: if set, truncate the fused result to this many items.

    Returns:
        ``[(doc_id, fused_score), ...]`` sorted by score descending.
    """
    scores: dict[str, float] = defaultdict(float)
    for ranked in ranked_lists:
        for rank, doc_id in enumerate(ranked):
            scores[doc_id] += 1.0 / (k + rank + 1)

    fused = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return fused[:top_n] if top_n is not None else fused
