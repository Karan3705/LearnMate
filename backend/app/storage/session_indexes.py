import hashlib
import json
from typing import Any, Dict, Iterable, List, Tuple

from storage.document_repository import VisitorDocumentRepository
from vectorstore.bm25 import BM25Index
from vectorstore.vectordb import create_faiss_index


def get_session_indexes(
    repository: VisitorDocumentRepository,
    visitor_scope: str,
    selected_ids: Iterable[str],
    visitor_documents: List[Dict[str, Any]],
    cache: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Any, BM25Index]:
    """Load selected visitor chunks and cache their in-memory retrieval indexes."""
    selected = list(dict.fromkeys(selected_ids))
    if not selected:
        raise ValueError("Select at least one document before searching.")

    documents_by_id = {
        document["document_id"]: document
        for document in visitor_documents
        if document.get("status") == "ready"
    }
    if set(selected) - set(documents_by_id):
        raise ValueError("A selected document is no longer available.")

    revision = [
        {
            "id": document_id,
            "created_at": documents_by_id[document_id].get("created_at"),
            "content_sha256": documents_by_id[document_id].get("content_sha256"),
            "chunk_count": documents_by_id[document_id].get("chunk_count"),
            "embedding_model": documents_by_id[document_id].get("embedding_model"),
        }
        for document_id in sorted(selected)
    ]
    cache_key = hashlib.sha256(
        json.dumps(
            {"scope": visitor_scope, "documents": revision},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    if cache_key in cache:
        cached = cache[cache_key]
        return cached["documents"], cached["faiss"], cached["bm25"]

    embedded_documents = repository.load_documents(selected)
    if not embedded_documents:
        raise ValueError("The selected documents contain no searchable chunks.")

    faiss_index = create_faiss_index(embedded_documents)
    bm25_index = BM25Index(index_path=None)
    bm25_index.sync_documents(embedded_documents)
    cache[cache_key] = {
        "documents": embedded_documents,
        "faiss": faiss_index,
        "bm25": bm25_index,
    }

    while len(cache) > 2:
        cache.pop(next(iter(cache)))

    return embedded_documents, faiss_index, bm25_index
