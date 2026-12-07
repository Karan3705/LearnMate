import math
from typing import Any, Dict, Iterable, List, Optional, Sequence

from vectorstore.document_ids import get_chunk_id, with_document_ids
from vectorstore.retrieval_config import DEFAULT_FINAL_TOP_K, DEFAULT_RRF_K


def reciprocal_rank_fusion(
    result_lists: Iterable[Sequence[Dict[str, Any]]],
    top_k: int = DEFAULT_FINAL_TOP_K,
    rrf_k: int = DEFAULT_RRF_K,
    weights: Optional[Sequence[float]] = None,
) -> List[Dict[str, Any]]:
    """Fuse ranked lists by chunk ID, optionally weighting each list's votes."""
    if top_k <= 0:
        return []
    if rrf_k < 0:
        raise ValueError("rrf_k must be non-negative")

    ranked_lists = list(result_lists)
    if weights is None:
        list_weights = [1.0] * len(ranked_lists)
    else:
        list_weights = list(weights)
        if len(list_weights) != len(ranked_lists):
            raise ValueError("Each ranked result list must have one weight")
        if any(
            not math.isfinite(weight) or weight <= 0
            for weight in list_weights
        ):
            raise ValueError("RRF weights must be finite positive numbers")

    fused_scores: Dict[str, float] = {}
    fused_documents: Dict[str, Dict[str, Any]] = {}
    first_seen_order: Dict[str, int] = {}
    next_order = 0

    for results, weight in zip(ranked_lists, list_weights):
        seen_in_list = set()
        for rank, result in enumerate(results, start=1):
            document = with_document_ids(result)
            chunk_id = get_chunk_id(document)
            if chunk_id in seen_in_list:
                continue
            seen_in_list.add(chunk_id)
            if chunk_id not in fused_documents:
                fused_documents[chunk_id] = document
                first_seen_order[chunk_id] = next_order
                next_order += 1
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + (
                weight / (rrf_k + rank)
            )

    ordered_ids = sorted(
        fused_scores,
        key=lambda chunk_id: (
            -fused_scores[chunk_id],
            first_seen_order[chunk_id],
        ),
    )
    results = []
    for chunk_id in ordered_ids[:top_k]:
        document = dict(fused_documents[chunk_id])
        document["rrf_score"] = fused_scores[chunk_id]
        results.append(document)
    return results
