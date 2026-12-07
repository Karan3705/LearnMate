import hashlib
import json
import os
import re
import tempfile
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Set

from rank_bm25 import BM25Okapi

from vectorstore.document_ids import get_chunk_id, with_document_ids
from vectorstore.retrieval_config import DEFAULT_BM25_TOP_K


DEFAULT_INDEX_PATH = os.path.join(
    os.path.dirname(__file__), "indexes", "bm25_corpus.json"
)
_TOKEN_PATTERN = re.compile(r"\w+", flags=re.UNICODE)


def tokenize(text: str) -> List[str]:
    """Normalize text into lowercase word tokens without external NLP models."""
    return _TOKEN_PATTERN.findall(text.casefold())


class BM25Index:
    """Persistent keyword index built from the same embedded chunks as FAISS."""

    def __init__(self, index_path: Optional[str] = DEFAULT_INDEX_PATH) -> None:
        self.index_path = index_path
        self._documents: List[Dict[str, Any]] = []
        self._searchable_documents: List[Dict[str, Any]] = []
        self._searchable_tokens: List[List[str]] = []
        self._bm25: Optional[BM25Okapi] = None
        self._fingerprint = self._fingerprint_documents([])
        if self.index_path and os.path.exists(self.index_path):
            self._load()

    @staticmethod
    def _deduplicate(documents: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        unique_documents: List[Dict[str, Any]] = []
        seen_ids = set()
        for document in documents:
            identified = with_document_ids(document)
            identified.pop("embedding", None)
            chunk_id = get_chunk_id(identified)
            if chunk_id in seen_ids:
                continue
            seen_ids.add(chunk_id)
            unique_documents.append(identified)
        return unique_documents

    @staticmethod
    def _fingerprint_documents(documents: Sequence[Dict[str, Any]]) -> str:
        chunk_ids = [get_chunk_id(document) for document in documents]
        return hashlib.sha256(
            json.dumps(chunk_ids, ensure_ascii=False).encode("utf-8")
        ).hexdigest()

    def _build(self, documents: List[Dict[str, Any]]) -> None:
        self._documents = documents
        self._searchable_documents = []
        self._searchable_tokens = []
        tokenized_corpus: List[List[str]] = []

        for document in documents:
            tokens = tokenize(str(document.get("text", "")))
            if tokens:
                self._searchable_documents.append(document)
                self._searchable_tokens.append(tokens)
                tokenized_corpus.append(tokens)

        self._bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None
        self._fingerprint = self._fingerprint_documents(documents)

    def _load(self) -> None:
        with open(self.index_path, "r", encoding="utf-8") as index_file:
            payload = json.load(index_file)
        documents = self._deduplicate(payload.get("documents", []))
        fingerprint = self._fingerprint_documents(documents)
        if fingerprint != payload.get("fingerprint"):
            raise ValueError(f"BM25 index fingerprint mismatch: {self.index_path}")
        self._build(documents)

    def _persist(self) -> None:
        if not self.index_path:
            return
        directory = os.path.dirname(os.path.abspath(self.index_path))
        os.makedirs(directory, exist_ok=True)
        payload = {
            "fingerprint": self._fingerprint,
            "documents": self._documents,
        }

        file_descriptor, temporary_path = tempfile.mkstemp(
            prefix="bm25_", suffix=".tmp", dir=directory
        )
        try:
            with os.fdopen(file_descriptor, "w", encoding="utf-8") as index_file:
                json.dump(payload, index_file, ensure_ascii=False)
            os.replace(temporary_path, self.index_path)
        finally:
            if os.path.exists(temporary_path):
                os.remove(temporary_path)

    def sync_documents(self, documents: Sequence[Dict[str, Any]]) -> bool:
        """Replace the indexed chunk collection if its stable IDs have changed."""
        unique_documents = self._deduplicate(documents)
        fingerprint = self._fingerprint_documents(unique_documents)
        if fingerprint == self._fingerprint:
            return False

        self._build(unique_documents)
        self._persist()
        return True

    def remove_document(self, document_id: str) -> int:
        """Remove every indexed chunk belonging to a document ID."""
        remaining = [
            document
            for document in self._documents
            if document.get("document_id") != document_id
        ]
        removed_count = len(self._documents) - len(remaining)
        if removed_count:
            self._build(remaining)
            self._persist()
        return removed_count

    def retrieve(
        self,
        query: str,
        k: int = DEFAULT_BM25_TOP_K,
        document_ids: Optional[Set[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Return the highest-ranked matching chunks with their BM25 scores."""
        query_tokens = tokenize(query)
        if not query_tokens or k <= 0 or self._bm25 is None:
            return []

        query_terms = set(query_tokens)
        scores = self._bm25.get_scores(query_tokens)
        candidates = [
            position
            for position, tokens in enumerate(self._searchable_tokens)
            if query_terms.intersection(tokens)
            and (
                document_ids is None
                or self._searchable_documents[position].get("document_id")
                in document_ids
            )
        ]
        candidates.sort(key=lambda position: float(scores[position]), reverse=True)

        results = []
        for position in candidates[:k]:
            document = dict(self._searchable_documents[position])
            document["score"] = float(scores[position])
            results.append(document)
        return results


@lru_cache(maxsize=4)
def get_bm25_index(index_path: str = DEFAULT_INDEX_PATH) -> BM25Index:
    """Return one reusable index manager per persistence path."""
    return BM25Index(index_path=index_path)
