import hmac
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Set

from vectorstore.bm25 import BM25Index
from vectorstore.document_ids import get_chunk_id, with_document_ids
from vectorstore.retrieval import retrieve_documents_many
from vectorstore.retrieval_config import HybridRetrievalConfig
from vectorstore.rrf import reciprocal_rank_fusion
from vectorstore.vectordb import create_faiss_index


class SessionRetrievalIndex:
    """FAISS and BM25 indexes scoped to one server-owned Streamlit session."""

    def __init__(self, owner_id: str) -> None:
        if not owner_id:
            raise ValueError("A server-generated session owner ID is required")
        self._owner_id = owner_id
        self._documents: List[Dict[str, Any]] = []
        self._faiss_index: Optional[Any] = None
        self._bm25_index = BM25Index(index_path=None)
        self._fingerprint: Optional[tuple] = None

    @property
    def documents(self) -> Sequence[Dict[str, Any]]:
        return tuple(self._documents)

    def sync_documents(
        self,
        documents: Sequence[Dict[str, Any]],
        faiss_index: Optional[Any] = None,
    ) -> bool:
        """Update both session indexes only when the chunk collection changes."""
        unique_documents = []
        seen_ids = set()
        for document in documents:
            identified = with_document_ids(document)
            chunk_id = get_chunk_id(identified)
            if chunk_id in seen_ids:
                continue
            seen_ids.add(chunk_id)
            unique_documents.append(identified)

        fingerprint = tuple(get_chunk_id(document) for document in unique_documents)
        if fingerprint == self._fingerprint and faiss_index is None:
            return False

        if unique_documents:
            index = (
                faiss_index
                if faiss_index is not None
                else create_faiss_index(unique_documents)
            )
            if index.ntotal != len(unique_documents):
                raise ValueError("FAISS index and session chunks are out of sync")
            self._faiss_index = index
        else:
            self._faiss_index = None

        self._bm25_index.sync_documents(unique_documents)
        self._documents = unique_documents
        self._fingerprint = fingerprint
        return True

    def authorize(self, user_id: str) -> None:
        """Verify the caller is using the server-created session scope."""
        if not isinstance(user_id, str) or not hmac.compare_digest(
            user_id, self._owner_id
        ):
            raise PermissionError("Retrieval is not authorized for this session")


def document_ids_for_sources(
    documents: Sequence[Dict[str, Any]],
    sources: Optional[Iterable[str]] = None,
) -> Set[str]:
    """Resolve legacy source-name filters to IDs from the server-side collection."""
    allowed_sources = set(sources) if sources is not None else None
    selected_ids = set()

    for document in documents:
        identified = with_document_ids(document)
        if allowed_sources is None:
            selected_ids.add(identified["document_id"])
            continue

        metadata = identified.get("metadata") or {}
        source_values = {
            str(metadata[key])
            for key in (
                "filename",
                "file_name",
                "file",
                "video_url",
                "link",
                "timestamped_link",
            )
            if metadata.get(key)
        }
        if source_values.intersection(allowed_sources):
            selected_ids.add(identified["document_id"])

    return selected_ids


def retrieve_relevant_chunks(
    query: str,
    selected_document_ids: Optional[Iterable[str]],
    user_id: str,
    top_k: int,
    *,
    retrieval_index: SessionRetrievalIndex,
    additional_queries: Optional[Sequence[str]] = None,
    dense_queries: Optional[Sequence[str]] = None,
    bm25_queries: Optional[Sequence[str]] = None,
    retriever_mode: Literal["hybrid", "dense", "bm25"] = "hybrid",
) -> List[Dict[str, Any]]:
    """Retrieve authorized session chunks using shared FAISS, BM25, and RRF."""
    retrieval_index.authorize(user_id)
    if top_k <= 0 or not retrieval_index._documents:
        return []
    if retriever_mode not in {"hybrid", "dense", "bm25"}:
        raise ValueError(f"Unknown retriever mode: {retriever_mode}")

    owned_ids = {
        document["document_id"] for document in retrieval_index._documents
    }
    selected_ids = owned_ids if selected_document_ids is None else set(
        selected_document_ids
    )
    unauthorized_ids = selected_ids.difference(owned_ids)
    if unauthorized_ids:
        raise PermissionError(
            "Selected document IDs are not owned by this session"
        )
    if not selected_ids:
        return []

    config = HybridRetrievalConfig.from_env()
    legacy_queries = [query] + list(additional_queries or [])

    def normalize_queries(candidates: Iterable[str]) -> List[str]:
        normalized_queries = []
        seen_queries = set()
        for candidate in candidates:
            normalized = " ".join(candidate.split())
            key = normalized.casefold()
            if normalized and key not in seen_queries:
                seen_queries.add(key)
                normalized_queries.append(normalized)
        return normalized_queries

    dense_candidates = [query] + list(
        dense_queries if dense_queries is not None else legacy_queries[1:]
    )
    bm25_candidates = [query] + list(
        bm25_queries if bm25_queries is not None else legacy_queries[1:]
    )
    normalized_dense_queries = normalize_queries(dense_candidates)
    normalized_bm25_queries = normalize_queries(bm25_candidates)
    if retriever_mode == "dense":
        normalized_bm25_queries = []
    elif retriever_mode == "bm25":
        normalized_dense_queries = []
    if not normalized_dense_queries and not normalized_bm25_queries:
        return []

    result_lists = []
    weights = []
    if normalized_dense_queries:
        dense_weight = 1.0 / len(normalized_dense_queries)
        dense_result_lists = retrieve_documents_many(
            normalized_dense_queries,
            retrieval_index._faiss_index,
            retrieval_index._documents,
            k=len(retrieval_index._documents),
        )
        for dense_results in dense_result_lists:
            dense_results = [
                document
                for document in dense_results
                if document.get("document_id") in selected_ids
            ][:config.dense_top_k]
            result_lists.append(dense_results)
            weights.append(dense_weight)

    if normalized_bm25_queries:
        bm25_weight = 1.0 / len(normalized_bm25_queries)
        for search_query in normalized_bm25_queries:
            bm25_results = retrieval_index._bm25_index.retrieve(
                search_query,
                k=config.bm25_top_k,
                document_ids=selected_ids,
            )
            result_lists.append(bm25_results)
            weights.append(bm25_weight)

    return reciprocal_rank_fusion(
        result_lists,
        top_k=top_k,
        rrf_k=config.rrf_k,
        weights=weights,
    )
