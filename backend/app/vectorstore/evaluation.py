import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Set, Tuple

from rag.query_rewriting import QueryRewritePlan, QueryRewriter
from vectorstore.bm25 import BM25Index
from vectorstore.document_ids import get_chunk_id
from vectorstore.retrieval import retrieve_documents
from vectorstore.retrieval_config import HybridRetrievalConfig
from vectorstore.retrieval_service import (
    SessionRetrievalIndex,
    retrieve_relevant_chunks,
)
from vectorstore.rrf import reciprocal_rank_fusion

_EVALUATION_TOP_K = 10


@dataclass(frozen=True)
class EvaluationCase:
    """A query and the IDs of chunks judged relevant for it."""

    query: str
    relevant_chunk_ids: Set[str]
    conversation_history: Optional[Sequence[Dict[str, Any]]] = None
    expected_citation_chunk_ids: Optional[Set[str]] = None


AnswerEvaluator = Callable[
    [EvaluationCase, Sequence[Dict[str, Any]]],
    Tuple[bool, Set[str]],
]


def build_query_rewrite_plans(
    cases: Sequence[EvaluationCase],
    rewriter: QueryRewriter,
) -> List[QueryRewritePlan]:
    """Build one bounded rewrite plan per evaluation query."""
    return [
        rewriter.rewrite(
            case.query,
            conversation_history=case.conversation_history,
        )
        for case in cases
    ]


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


def compare_query_rewriting_methods(
    cases: Sequence[EvaluationCase],
    rewrite_plans: Sequence[QueryRewritePlan],
    retrieval_index: SessionRetrievalIndex,
    user_id: str,
    selected_document_ids: Set[str],
    top_k: int = _EVALUATION_TOP_K,
    answer_evaluator: Optional[AnswerEvaluator] = None,
) -> Dict[str, Dict[str, float]]:
    """Compare baseline and rewritten retrieval through the shared service.

    The optional evaluator can generate/judge answers and return the cited chunk
    IDs. Without a labeled answer evaluator, only retrieval metrics are reported.
    """
    if not cases:
        raise ValueError("At least one evaluation case is required")
    if len(cases) != len(rewrite_plans):
        raise ValueError("Each evaluation case must have one rewrite plan")
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if any(not case.relevant_chunk_ids for case in cases):
        raise ValueError("Each evaluation case must include relevant chunk IDs")

    baseline_plans = [QueryRewritePlan(original_query=case.query) for case in cases]
    contextual_plans = [
        QueryRewritePlan(
            original_query=case.query,
            contextual_query=plan.contextual_query,
        )
        for case, plan in zip(cases, rewrite_plans)
    ]
    keyword_plans = [
        QueryRewritePlan(
            original_query=case.query,
            expansion_terms=list(plan.expansion_terms),
        )
        for case, plan in zip(cases, rewrite_plans)
    ]
    decomposition_plans = [
        QueryRewritePlan(
            original_query=case.query,
            subqueries=list(plan.subqueries),
        )
        for case, plan in zip(cases, rewrite_plans)
    ]
    variants: Dict[
        str,
        Tuple[
            List[QueryRewritePlan],
            Literal["dense", "bm25", "hybrid"],
        ],
    ] = {
        "faiss_only": (baseline_plans, "dense"),
        "bm25_only": (baseline_plans, "bm25"),
        "hybrid_rrf": (baseline_plans, "hybrid"),
        "hybrid_contextual": (contextual_plans, "hybrid"),
        "hybrid_keyword_expansion": (keyword_plans, "hybrid"),
        "hybrid_decomposition": (decomposition_plans, "hybrid"),
        "hybrid_full_rewriting": (list(rewrite_plans), "hybrid"),
    }

    first_case = cases[0]
    retrieve_relevant_chunks(
        first_case.query,
        selected_document_ids,
        user_id,
        top_k,
        retrieval_index=retrieval_index,
        retriever_mode="dense",
    )

    report: Dict[str, Dict[str, float]] = {}
    for variant, (plans, retriever_mode) in variants.items():
        ranked_results: List[List[Dict[str, Any]]] = []
        latencies: List[float] = []
        answer_correctness: List[float] = []
        citation_precisions: List[float] = []
        citation_recalls: List[float] = []

        for case, plan in zip(cases, plans):
            started_at = time.perf_counter()
            results = retrieve_relevant_chunks(
                case.query,
                selected_document_ids,
                user_id,
                top_k,
                retrieval_index=retrieval_index,
                dense_queries=plan.dense_queries,
                bm25_queries=plan.bm25_queries,
                retriever_mode=retriever_mode,
            )
            latencies.append((time.perf_counter() - started_at) * 1000)
            ranked_results.append(results)

            if answer_evaluator is not None:
                is_correct, cited_chunk_ids = answer_evaluator(case, results)
                answer_correctness.append(float(is_correct))
                expected_citations = case.expected_citation_chunk_ids
                if expected_citations is not None:
                    cited = set(cited_chunk_ids)
                    correct_citations = cited.intersection(expected_citations)
                    citation_precisions.append(
                        len(correct_citations) / len(cited) if cited else 0.0
                    )
                    citation_recalls.append(
                        len(correct_citations) / len(expected_citations)
                        if expected_citations
                        else 0.0
                    )

        metrics = _metrics(ranked_results, cases)
        metrics["latency_ms"] = sum(latencies) / len(latencies)
        if answer_correctness:
            metrics["answer_correctness"] = (
                sum(answer_correctness) / len(answer_correctness)
            )
        if citation_precisions:
            precision = sum(citation_precisions) / len(citation_precisions)
            recall = sum(citation_recalls) / len(citation_recalls)
            metrics["citation_precision"] = precision
            metrics["citation_recall"] = recall
            metrics["citation_f1"] = (
                2 * precision * recall / (precision + recall)
                if precision + recall
                else 0.0
            )
        report[variant] = metrics

    return report
