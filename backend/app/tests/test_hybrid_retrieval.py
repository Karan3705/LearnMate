import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import faiss
import numpy as np
import pymupdf

from embeddings.embedding_model import EmbeddingModel
from ingestion.pdf_loader import PDFLoader
from rag import qa_pipeline as qa_module
from rag.citation_handler import format_citations
from vectorstore.bm25 import BM25Index, tokenize
from vectorstore.document_ids import with_document_ids
from vectorstore.evaluation import EvaluationCase, compare_retrieval_methods
from vectorstore.retrieval import retrieve_documents
from vectorstore.retrieval_config import HybridRetrievalConfig
from vectorstore.rrf import reciprocal_rank_fusion


def make_document(text, filename, page=1, **metadata):
    source_metadata = {
        "source": "pdf",
        "filename": filename,
        "page": page,
    }
    source_metadata.update(metadata)
    return {"text": text, "metadata": source_metadata}


class BM25Tests(unittest.TestCase):
    def test_exact_technical_terms_and_normalized_tokens(self):
        with tempfile.TemporaryDirectory() as directory:
            index = BM25Index(os.path.join(directory, "bm25.json"))
            index.sync_documents(
                [
                    make_document(
                        "CUDA kernels accelerate GPU matrix multiplication.",
                        "gpu.pdf",
                    ),
                    make_document("A short note about garden plants.", "garden.pdf"),
                ]
            )

            results = index.retrieve("CUDA-kernels!", k=5)

        self.assertEqual(len(results), 1)
        self.assertIn("CUDA kernels", results[0]["text"])
        self.assertGreaterEqual(results[0]["score"], 0)
        self.assertEqual(tokenize("CUDA, Kernels!"), ["cuda", "kernels"])

    def test_empty_query_and_empty_documents_are_safe(self):
        with tempfile.TemporaryDirectory() as directory:
            index = BM25Index(os.path.join(directory, "bm25.json"))
            index.sync_documents(
                [
                    make_document("", "empty.pdf"),
                    make_document("   !!! ", "punctuation.pdf"),
                ]
            )

            self.assertEqual(index.retrieve("CUDA"), [])
            self.assertEqual(index.retrieve("!!!"), [])

    def test_multiple_documents_persist_and_document_removal(self):
        with tempfile.TemporaryDirectory() as directory:
            index_path = os.path.join(directory, "bm25.json")
            index = BM25Index(index_path)
            documents = [
                make_document("PyTorch tensors support autograd.", "torch.pdf"),
                make_document("JAX arrays support transformations.", "jax.pdf"),
            ]
            index.sync_documents(documents)
            second_instance = BM25Index(index_path)

            self.assertEqual(len(second_instance.retrieve("autograd")), 1)
            first_document_id = index._documents[0]["document_id"]
            self.assertEqual(index.remove_document(first_document_id), 1)
            self.assertEqual(index.retrieve("autograd"), [])
            self.assertEqual(index.retrieve("transformations")[0]["metadata"]["filename"], "jax.pdf")

    def test_duplicate_chunks_are_indexed_once(self):
        with tempfile.TemporaryDirectory() as directory:
            index = BM25Index(os.path.join(directory, "bm25.json"))
            duplicate = make_document("Exact duplicate keyword match.", "same.pdf")
            index.sync_documents([duplicate, duplicate])

        self.assertEqual(len(index._documents), 1)

    def test_embed_documents_adds_stable_ids_and_deduplicates(self):
        model = EmbeddingModel.__new__(EmbeddingModel)
        model.embed_batch = lambda texts: [[1.0] for _ in texts]
        source = make_document("Repeated content", "same.pdf")

        embedded = model.embed_documents([source, source])

        self.assertEqual(len(embedded), 1)
        self.assertTrue(embedded[0]["chunk_id"].startswith("chunk_"))
        self.assertTrue(embedded[0]["document_id"].startswith("doc_"))


class PDFLoaderTests(unittest.TestCase):
    def test_pdf_loader_uses_pymupdf_and_preserves_page_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            pdf_path = os.path.join(directory, "lesson.pdf")
            pdf = pymupdf.open()
            page = pdf.new_page()
            page.insert_text((72, 72), "PDF import smoke test")
            pdf.save(pdf_path)
            pdf.close()

            documents = PDFLoader().load_pdf(pdf_path)

        self.assertEqual(len(documents), 1)
        self.assertEqual(documents[0]["metadata"]["page"], 1)
        self.assertIn("PDF import smoke test", documents[0]["text"])


class DenseAndFusionTests(unittest.TestCase):
    def test_faiss_retrieval_preserves_existing_dense_behavior(self):
        documents = [
            {"text": "first", "metadata": {"source": "pdf", "page": 1}},
            {"text": "second", "metadata": {"source": "pdf", "page": 2}},
        ]
        index = faiss.IndexFlatIP(2)
        vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype="float32")
        faiss.normalize_L2(vectors)
        index.add(vectors)
        fake_model = SimpleNamespace(encode=Mock(return_value=[[1.0, 0.0]]))

        with patch("vectorstore.retrieval.extract_keywords", return_value="query"):
            with patch("vectorstore.retrieval._get_embedding_model", return_value=fake_model):
                results = retrieve_documents("query", index, documents, k=2)

        self.assertEqual(results, [documents[0]])

    def test_rrf_scores_deduplicates_and_keeps_single_list_results(self):
        dense_first = make_document("shared chunk", "shared.pdf")
        dense_second = make_document("dense-only chunk", "dense.pdf")
        bm25_first = dict(dense_first)
        bm25_second = make_document("keyword-only chunk", "keyword.pdf")

        fused = reciprocal_rank_fusion(
            [[dense_first, dense_second], [bm25_first, bm25_second]],
            top_k=5,
            rrf_k=60,
        )

        self.assertEqual([document["text"] for document in fused], [
            "shared chunk",
            "dense-only chunk",
            "keyword-only chunk",
        ])
        self.assertEqual(fused[0]["rrf_score"], 2 / 61)
        self.assertEqual(fused[1]["rrf_score"], 1 / 62)
        self.assertEqual(fused[2]["rrf_score"], 1 / 62)
        self.assertEqual(len({document["chunk_id"] for document in fused}), 3)

    def test_fusion_preserves_pdf_and_youtube_citations(self):
        pdf = make_document("PDF text", "course.pdf", page=7)
        youtube = {
            "text": "Video text",
            "metadata": {
                "source": "youtube",
                "video_id": "video-1",
                "title": "Lecture",
                "link": "https://youtube.com/watch?v=video-1",
                "timestamp": "02:10",
            },
        }

        fused = reciprocal_rank_fusion([[pdf, youtube]], top_k=5)
        citations = format_citations(fused)

        self.assertEqual(fused[0]["metadata"]["page"], 7)
        self.assertEqual(citations[0]["page"], 7)
        self.assertEqual(citations[1]["timestamp"], "02:10")
        self.assertEqual(citations[1]["link"], youtube["metadata"]["link"])

    def test_comparison_framework_reports_all_three_methods_and_metrics(self):
        documents = [
            with_document_ids(make_document("autograd in PyTorch", "torch.pdf")),
            with_document_ids(make_document("array transforms in JAX", "jax.pdf")),
        ]
        faiss_index = object()
        case = EvaluationCase(
            query="autograd",
            relevant_chunk_ids={documents[0]["chunk_id"]},
        )
        with patch(
            "vectorstore.evaluation.retrieve_documents",
            return_value=[documents[0]],
        ):
            report = compare_retrieval_methods(
                [case],
                documents,
                faiss_index,
                config=HybridRetrievalConfig(),
                bm25_index=BM25Index(index_path=None),
            )

        self.assertEqual(set(report), {"faiss_only", "bm25_only", "hybrid_rrf"})
        for metrics in report.values():
            self.assertEqual(metrics["recall@5"], 1.0)
            self.assertEqual(metrics["recall@10"], 1.0)
            self.assertEqual(metrics["mrr"], 1.0)
            self.assertGreaterEqual(metrics["latency_ms"], 0.0)


class QAPipelineTests(unittest.TestCase):
    def test_hybrid_pipeline_returns_answer_and_source_metadata_without_api(self):
        pdf = make_document("BM25 finds reciprocal rank fusion.", "topic.pdf", page=4)
        youtube = {
            "text": "A video explaining rank fusion.",
            "metadata": {
                "source": "youtube",
                "video_id": "lesson-1",
                "title": "Lesson",
                "link": "https://youtube.com/watch?v=lesson-1",
                "timestamp": "03:25",
            },
        }
        documents = [pdf, youtube]
        bm25_index = BM25Index(index_path=None)
        bm25_index.sync_documents(documents)
        fake_client = SimpleNamespace(
            models=SimpleNamespace(
                generate_content=Mock(
                    return_value=SimpleNamespace(text="RRF combines ranked lists.")
                )
            )
        )

        with patch.object(qa_module, "client", fake_client):
            with patch.object(qa_module, "index_exists", return_value=False):
                with patch.object(qa_module, "rebuild_index", return_value=object()):
                    with patch.object(
                        qa_module, "retrieve_documents", return_value=[youtube]
                    ):
                        with patch.object(
                            qa_module, "get_bm25_index", return_value=bm25_index
                        ):
                            with patch.dict(
                                os.environ,
                                {
                                    "DENSE_TOP_K": "10",
                                    "BM25_TOP_K": "10",
                                    "FINAL_TOP_K": "5",
                                    "RRF_K": "60",
                                },
                            ):
                                answer, sources = qa_module.qa_pipeline(
                                    "reciprocal rank fusion", documents
                                )

        citation_types = {citation["type"] for citation in format_citations(sources)}
        self.assertEqual(answer, "RRF combines ranked lists.")
        self.assertEqual(citation_types, {"PDF", "YouTube"})
        self.assertEqual(
            next(doc for doc in sources if doc["metadata"]["source"] == "pdf")[
                "metadata"
            ]["page"],
            4,
        )


if __name__ == "__main__":
    unittest.main()
