import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set

from vectorstore.bm25 import BM25Index
from vectorstore.document_ids import get_chunk_id
from vectorstore.retrieval import retrieve_documents
from vectorstore.retrieval_config import HybridRetrievalConfig
from vectorstore.rrf import reciprocal_rank_fusion

_EVALUATION_TOP_K = 10


@dataclass(frozen=True)
class EvaluationCase:
    """A query and the IDs of chunks judged relevant for it."""

    query: str
    relevant_chunk_ids: Set[str]


def _metrics(
    ranked_results: Sequence[Sequence[Dict[str, Any]]],
    cases: Sequence[EvaluationCase],
) -> Dict[str, float]:
    recall_at_5: List[float] = []
    recall_at_10: List[float] = []
    reciprocal_ranks: List[float] = []

    for results, case in zip(ranked_results, cases):
        relevant = case.relevant_chunk_ids
        result_ids = [get_chunk_id(document) for document in results]
        recall_at_5.append(
            len(set(result_ids[:5]).intersection(relevant)) / len(relevant)
        )
        recall_at_10.append(
            len(set(result_ids[:10]).intersection(relevant)) / len(relevant)
        )
        reciprocal_rank = 0.0
        for rank, chunk_id in enumerate(result_ids, start=1):
            if chunk_id in relevant:
                reciprocal_rank = 1.0 / rank
                break
        reciprocal_ranks.append(reciprocal_rank)

    return {
        "recall@5": sum(recall_at_5) / len(cases),
        "recall@10": sum(recall_at_10) / len(cases),
        "mrr": sum(reciprocal_ranks) / len(cases),
    }


def compare_retrieval_methods(
    cases: Sequence[EvaluationCase],
    embedded_docs: Sequence[Dict[str, Any]],
    faiss_index: Any,
    config: HybridRetrievalConfig = HybridRetrievalConfig(),
    bm25_index: Optional[BM25Index] = None,
) -> Dict[str, Dict[str, float]]:
    """Measure FAISS-only, BM25-only, and hybrid retrieval on labeled queries.

    Retrieval lists are sized to at least ten results so Recall@10 is measured
    consistently, even when the production final_top_k is smaller. One warmup
    call excludes model initialization from the reported retrieval latency.
    """
    if not cases:
        raise ValueError("At least one evaluation case is required")
    if any(not case.relevant_chunk_ids for case in cases):
        raise ValueError("Each evaluation case must include relevant chunk IDs")

    index = bm25_index or BM25Index(index_path=None)
    index.sync_documents(embedded_docs)
    dense_k = max(config.dense_top_k, _EVALUATION_TOP_K)
    bm25_k = max(config.bm25_top_k, _EVALUATION_TOP_K)
    final_k = max(config.final_top_k, _EVALUATION_TOP_K)
    warmup_query = cases[0].query
    retrieve_documents(warmup_query, faiss_index, embedded_docs, k=dense_k)
    index.retrieve(warmup_query, k=bm25_k)
    ranked_results: Dict[str, List[List[Dict[str, Any]]]] = {
        "faiss_only": [],
        "bm25_only": [],
        "hybrid_rrf": [],
    }
    latency_ms: Dict[str, List[float]] = {
        name: [] for name in ranked_results
    }

    for case in cases:
        methods = (
            (
                "faiss_only",
                lambda: retrieve_documents(
                    case.query, faiss_index, embedded_docs, k=dense_k
                ),
            ),
            ("bm25_only", lambda: index.retrieve(case.query, k=bm25_k)),
            (
                "hybrid_rrf",
                lambda: reciprocal_rank_fusion(
                    [
                        retrieve_documents(
                            case.query, faiss_index, embedded_docs, k=dense_k
                        ),
                        index.retrieve(case.query, k=bm25_k),
                    ],
                    top_k=final_k,
                    rrf_k=config.rrf_k,
                ),
            ),
        )
        for name, retrieve in methods:
            started_at = time.perf_counter()
            results = retrieve()
            latency_ms[name].append((time.perf_counter() - started_at) * 1000)
            ranked_results[name].append(results)

    report: Dict[str, Dict[str, float]] = {}
    for name, results in ranked_results.items():
        report[name] = _metrics(results, cases)
        report[name]["latency_ms"] = sum(latency_ms[name]) / len(cases)
    return report
