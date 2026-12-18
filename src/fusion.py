"""Reciprocal Rank Fusion (RRF) - merges ranked lists from different retrievers.

    RRF(d) = sum over retrievers r of  w_r / (k + rank_r(d))

Why RRF instead of adding raw scores?  BM25 scores are unbounded (0..30+),
cosine similarities live in [-1, 1]; they are not comparable. RRF only uses
*ranks*, so no score normalisation or calibration is needed. A chunk ranked
highly by both retrievers beats one ranked first by only one of them.
k (default 60, from Cormack et al., 2009) damps the gap between top ranks.
"""
from __future__ import annotations

from collections import defaultdict


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[str]],
    k: int = 60,
    weights: dict[str, float] | None = None,
) -> list[tuple[str, float, dict[str, int]]]:
    """Fuse ranked id lists.

    Args:
        ranked_lists: retriever name -> ids ordered best first.
        k: smoothing constant.
        weights: optional per-retriever weight (default 1.0 each).

    Returns:
        (id, fused_score, {retriever: 1-based rank}) sorted by score, best first.
    """
    weights = weights or {}
    scores: dict[str, float] = defaultdict(float)
    ranks: dict[str, dict[str, int]] = defaultdict(dict)

    for name, ids in ranked_lists.items():
        w = weights.get(name, 1.0)
        for rank, doc_id in enumerate(ids, start=1):
            if name in ranks[doc_id]:  # ignore duplicates within one list
                continue
            ranks[doc_id][name] = rank
            scores[doc_id] += w / (k + rank)

    fused = [(doc_id, score, ranks[doc_id]) for doc_id, score in scores.items()]
    fused.sort(key=lambda item: (-item[1], item[0]))  # tie-break on id for determinism
    return fused
