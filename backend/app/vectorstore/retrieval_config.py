import os
from dataclasses import dataclass


DEFAULT_DENSE_TOP_K = 10
DEFAULT_BM25_TOP_K = 10
DEFAULT_FINAL_TOP_K = 5
DEFAULT_RRF_K = 60


@dataclass(frozen=True)
class HybridRetrievalConfig:
    """Configuration for dense, keyword, and fused retrieval depth."""

    dense_top_k: int = DEFAULT_DENSE_TOP_K
    bm25_top_k: int = DEFAULT_BM25_TOP_K
    final_top_k: int = DEFAULT_FINAL_TOP_K
    rrf_k: int = DEFAULT_RRF_K

    @classmethod
    def from_env(cls) -> "HybridRetrievalConfig":
        legacy_top_k = os.getenv("TOP_K")
        config = cls(
            dense_top_k=int(
                os.getenv("DENSE_TOP_K", legacy_top_k or str(DEFAULT_DENSE_TOP_K))
            ),
            bm25_top_k=int(os.getenv("BM25_TOP_K", str(DEFAULT_BM25_TOP_K))),
            final_top_k=int(
                os.getenv("FINAL_TOP_K", legacy_top_k or str(DEFAULT_FINAL_TOP_K))
            ),
            rrf_k=int(os.getenv("RRF_K", str(DEFAULT_RRF_K))),
        )
        if min(config.dense_top_k, config.bm25_top_k, config.final_top_k) <= 0:
            raise ValueError("Retrieval top-k settings must be positive integers")
        if config.rrf_k < 0:
            raise ValueError("RRF_K must be a non-negative integer")
        return config
