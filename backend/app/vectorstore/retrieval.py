from functools import lru_cache
from typing import Any, Dict, List, Sequence

from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
from nltk.tokenize import word_tokenize
from nltk import pos_tag

# Similarity threshold (recommended)
SIMILARITY_THRESHOLD = 0.2


@lru_cache(maxsize=1)
def _get_embedding_model() -> SentenceTransformer:
    """Load the existing dense embedding model only when retrieval is used."""
    return SentenceTransformer("all-MiniLM-L6-v2")


# -------------------------
# POS-based keyword extractor
# -------------------------
def extract_keywords(query: str) -> str:
    """
    Keep only important words:
    - Nouns (NN, NNS)
    - Adjectives (JJ)
    """
    try:
        tokens = word_tokenize(query)
        tagged = pos_tag(tokens)
    except LookupError:
        return query

    keywords = [
        word.lower() for word, pos in tagged
        if pos.startswith('NN') or pos.startswith('JJ')
    ]

    return " ".join(keywords)


# -------------------------
# Retrieval Function
# -------------------------
def retrieve_documents(
    query: str,
    index: Any,
    embedded_docs: Sequence[Dict[str, Any]],
    k: int = 3,
) -> List[Dict[str, Any]]:
    """
    Retrieve top-k similar documents using FAISS.
    Uses POS-filtered query for better retrieval.
    """
    return retrieve_documents_many([query], index, embedded_docs, k=k)[0]


def retrieve_documents_many(
    queries: Sequence[str],
    index: Any,
    embedded_docs: Sequence[Dict[str, Any]],
    k: int = 3,
) -> List[List[Dict[str, Any]]]:
    """Retrieve results for multiple queries using one embedding-model call."""
    if not queries:
        return []
    if k <= 0:
        return [[] for _ in queries]

    keyword_queries = []
    for query in queries:
        keyword_query = extract_keywords(query)
        if not keyword_query.strip():
            keyword_query = query
        keyword_queries.append(keyword_query)

    query_vectors = np.asarray(
        _get_embedding_model().encode(keyword_queries),
        dtype="float32",
    )
    if query_vectors.ndim == 1:
        query_vectors = query_vectors.reshape(1, -1)
    faiss.normalize_L2(query_vectors)

    distances, indices = index.search(query_vectors, k)

    results_by_query = []
    for query_distances, query_indices in zip(distances, indices):
        results = []
        for score, index_position in zip(query_distances, query_indices):
            if index_position == -1 or index_position >= len(embedded_docs):
                continue
            if score >= SIMILARITY_THRESHOLD:
                results.append(embedded_docs[index_position])
        results_by_query.append(results)
    return results_by_query