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
from quiz.quiz_generator import (
    QuizGenerator,
    _deduplicate_quiz_questions,
    build_retrieval_queries,
)
from rag import qa_pipeline as qa_module
from rag.citation_handler import format_citations
from rag.query_rewriting import QueryRewritePlan
from rag.query_rewriting import QueryRewritePlan
from vectorstore.bm25 import BM25Index, tokenize
from vectorstore.document_ids import with_document_ids
from vectorstore.evaluation import (
    EvaluationCase,
    compare_query_rewriting_methods,
    compare_retrieval_methods,
)
from vectorstore.retrieval import retrieve_documents, retrieve_documents_many
from vectorstore.retrieval_config import HybridRetrievalConfig
from vectorstore.retrieval_service import (
    SessionRetrievalIndex,
    document_ids_for_sources,
    retrieve_relevant_chunks,
)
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

    def test_multiple_dense_queries_use_one_embedding_batch(self):
        documents = [
            {"text": "first", "metadata": {"source": "pdf", "page": 1}},
            {"text": "second", "metadata": {"source": "pdf", "page": 2}},
        ]
        index = faiss.IndexFlatIP(2)
        vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype="float32")
        faiss.normalize_L2(vectors)
        index.add(vectors)
        fake_model = SimpleNamespace(
            encode=Mock(return_value=[[1.0, 0.0], [0.0, 1.0]])
        )

        with patch("vectorstore.retrieval.extract_keywords", side_effect=lambda query: query):
            with patch("vectorstore.retrieval._get_embedding_model", return_value=fake_model):
                results = retrieve_documents_many(
                    ["first query", "second query"], index, documents, k=2
                )

        self.assertEqual(results, [[documents[0]], [documents[1]]])
        fake_model.encode.assert_called_once_with(["first query", "second query"])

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

    def test_rrf_weights_normalize_query_list_contributions(self):
        first = make_document("first result", "first.pdf")
        second = make_document("second result", "second.pdf")

        fused = reciprocal_rank_fusion(
            [[first], [second]],
            top_k=2,
            rrf_k=60,
            weights=[0.5, 0.5],
        )

        self.assertEqual(fused[0]["rrf_score"], 0.5 / 61)
        self.assertEqual(fused[1]["rrf_score"], 0.5 / 61)
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([[first]], weights=[0.5, 0.5])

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

    def test_query_rewriting_evaluation_reports_seven_variants_and_quality_metrics(self):
        documents = [
            with_document_ids({
                "text": "CUDA kernels accelerate GPU matrix multiplication.",
                "embedding": [1.0, 0.0],
                "metadata": {"source": "pdf", "filename": "cuda.pdf", "page": 1},
            }),
            with_document_ids({
                "text": "JAX transforms arrays using gradient functions.",
                "embedding": [0.0, 1.0],
                "metadata": {"source": "pdf", "filename": "jax.pdf", "page": 2},
            }),
        ]
        retrieval_index = SessionRetrievalIndex("evaluation-session")
        retrieval_index.sync_documents(documents)
        case = EvaluationCase(
            query="unmatched query",
            relevant_chunk_ids={doc["chunk_id"] for doc in documents},
            expected_citation_chunk_ids={documents[0]["chunk_id"]},
        )
        rewrite_plan = QueryRewritePlan(
            original_query=case.query,
            contextual_query="CUDA kernel computation",
            expansion_terms=["JAX gradient functions"],
            subqueries=["CUDA kernels", "JAX array transforms"],
        )

        def fake_dense_retrieval(queries, index, embedded_docs, **kwargs):
            self.assertIsNotNone(index)
            self.assertTrue(embedded_docs)
            self.assertGreater(kwargs["k"], 0)
            results = []
            for query in queries:
                if "CUDA" in query:
                    results.append([documents[0]])
                elif "JAX" in query:
                    results.append([documents[1]])
                else:
                    results.append([])
            return results

        def answer_evaluator(evaluation_case, retrieved_docs):
            self.assertEqual(evaluation_case.query, case.query)
            cited_ids = (
                {retrieved_docs[0]["chunk_id"]} if retrieved_docs else set()
            )
            return True, cited_ids

        with patch(
            "vectorstore.retrieval_service.retrieve_documents_many",
            side_effect=fake_dense_retrieval,
        ):
            report = compare_query_rewriting_methods(
                [case],
                [rewrite_plan],
                retrieval_index,
                "evaluation-session",
                {doc["document_id"] for doc in documents},
                answer_evaluator=answer_evaluator,
            )

        self.assertEqual(len(report), 7)
        self.assertEqual(report["hybrid_full_rewriting"]["recall@5"], 1.0)
        self.assertEqual(
            report["hybrid_full_rewriting"]["answer_correctness"], 1.0
        )
        self.assertIn("citation_f1", report["hybrid_full_rewriting"])
        self.assertGreaterEqual(
            report["hybrid_full_rewriting"]["latency_ms"], 0.0
        )


class SharedRetrievalServiceTests(unittest.TestCase):
    def setUp(self):
        self.documents = [
            with_document_ids({
                "text": "CUDA kernels accelerate GPU matrix multiplication.",
                "embedding": [1.0, 0.0],
                "metadata": {
                    "source": "pdf",
                    "filename": "cuda.pdf",
                    "page": 8,
                    "section_title": "GPU Kernels",
                },
            }),
            with_document_ids({
                "text": "JAX transforms arrays with composable functions.",
                "embedding": [0.0, 1.0],
                "metadata": {
                    "source": "youtube",
                    "video_id": "jax-lesson",
                    "video_url": "https://youtube.com/watch?v=jax-lesson",
                    "timestamp": "04:20",
                    "section_title": "Array transforms",
                },
            }),
        ]
        self.retrieval_index = SessionRetrievalIndex("session-a")
        self.retrieval_index.sync_documents(self.documents)

    def test_selected_documents_are_authorized_and_metadata_is_preserved(self):
        fake_model = SimpleNamespace(
            encode=Mock(return_value=[[1.0, 0.0], [0.0, 1.0]])
        )
        selected_ids = {self.documents[0]["document_id"]}

        with patch("vectorstore.retrieval.extract_keywords", side_effect=lambda query: query):
            with patch("vectorstore.retrieval._get_embedding_model", return_value=fake_model):
                results = retrieve_relevant_chunks(
                    "CUDA kernels",
                    selected_ids,
                    "session-a",
                    top_k=5,
                    retrieval_index=self.retrieval_index,
                    additional_queries=["JAX arrays"],
                )

        self.assertTrue(results)
        self.assertEqual(
            {document["document_id"] for document in results}, selected_ids
        )
        self.assertEqual(results[0]["metadata"]["page"], 8)
        self.assertEqual(results[0]["metadata"]["section_title"], "GPU Kernels")
        self.assertTrue(results[0]["chunk_id"].startswith("chunk_"))

    def test_rejects_foreign_document_ids_and_wrong_session_owner(self):
        foreign_document = with_document_ids(
            make_document("Private unrelated content", "other-session.pdf")
        )
        with self.assertRaises(PermissionError):
            retrieve_relevant_chunks(
                "private",
                {foreign_document["document_id"]},
                "session-a",
                top_k=5,
                retrieval_index=self.retrieval_index,
            )
        with self.assertRaises(PermissionError):
            retrieve_relevant_chunks(
                "CUDA",
                {self.documents[0]["document_id"]},
                "session-b",
                top_k=5,
                retrieval_index=self.retrieval_index,
            )

    def test_empty_selection_does_not_fall_back_to_all_owned_documents(self):
        results = retrieve_relevant_chunks(
            "CUDA",
            set(),
            "session-a",
            top_k=5,
            retrieval_index=self.retrieval_index,
        )

        self.assertEqual(results, [])

    def test_multiple_search_queries_cover_distinct_chunks(self):
        def encode(texts):
            return [
                [0.0, 1.0] if "JAX" in text else [1.0, 0.0]
                for text in texts
            ]

        fake_model = SimpleNamespace(encode=encode)
        with patch("vectorstore.retrieval.extract_keywords", side_effect=lambda query: query):
            with patch("vectorstore.retrieval._get_embedding_model", return_value=fake_model):
                results = retrieve_relevant_chunks(
                    "CUDA",
                    document_ids_for_sources(self.documents),
                    "session-a",
                    top_k=5,
                    retrieval_index=self.retrieval_index,
                    additional_queries=["JAX arrays"],
                )

        self.assertEqual(
            {document["document_id"] for document in results},
            {document["document_id"] for document in self.documents},
        )
        youtube_result = next(
            document for document in results
            if document["metadata"]["source"] == "youtube"
        )
        self.assertEqual(youtube_result["metadata"]["timestamp"], "04:20")
        self.assertEqual(
            youtube_result["metadata"]["section_title"], "Array transforms"
        )

    def test_dense_and_bm25_receive_separate_query_sets(self):
        def encode(texts):
            return [
                [0.0, 1.0] if "JAX" in text else [1.0, 0.0]
                for text in texts
            ]

        fake_model = SimpleNamespace(encode=encode)
        with patch("vectorstore.retrieval.extract_keywords", side_effect=lambda query: query):
            with patch("vectorstore.retrieval._get_embedding_model", return_value=fake_model):
                results = retrieve_relevant_chunks(
                    "unmatched original",
                    document_ids_for_sources(self.documents),
                    "session-a",
                    top_k=5,
                    retrieval_index=self.retrieval_index,
                    dense_queries=["JAX arrays"],
                    bm25_queries=["CUDA kernels"],
                )

        self.assertEqual(
            {document["document_id"] for document in results},
            {document["document_id"] for document in self.documents},
        )


class QuizRetrievalTests(unittest.TestCase):
    def test_broad_topics_expand_to_multiple_distinct_queries(self):
        queries = build_retrieval_queries(
            "Neural networks and backpropagation",
            additional_queries=["backpropagation"],
        )

        self.assertEqual(
            queries,
            [
                "Neural networks and backpropagation",
                "Neural networks",
                "backpropagation",
            ],
        )

    def test_operating_system_topic_fallback_covers_core_subtopics(self):
        queries = build_retrieval_queries("Operating Systems")

        self.assertEqual(len(queries), 4)
        self.assertIn("CPU scheduling", queries[1])
        self.assertIn("memory management", queries[2])
        self.assertIn("file systems", queries[3])
        self.assertIn("deadlocks", queries[3])

    def test_quiz_uses_retrieved_chunks_and_deduplicates_same_source(self):
        documents = [
            with_document_ids({
                "text": "Neural networks use layers to transform input signals.",
                "embedding": [1.0, 0.0],
                "metadata": {"source": "pdf", "filename": "networks.pdf", "page": 2},
            }),
            with_document_ids({
                "text": "Backpropagation computes gradients to update model weights.",
                "embedding": [0.0, 1.0],
                "metadata": {"source": "pdf", "filename": "networks.pdf", "page": 3},
            }),
        ]
        retrieval_index = SessionRetrievalIndex("quiz-session")
        retrieval_index.sync_documents(documents)
        generator = QuizGenerator.__new__(QuizGenerator)
        generator.model = "test-model"
        generated_text = (
            "Question 1:\nWhat do neural network layers transform?\n"
            "A) Inputs\nB) Labels\nC) Files\nD) Pages\nAnswer: A\n"
            f"Source chunk: {documents[0]['chunk_id']}\n\n"
            "Question 2:\nWhat do layers in a neural network transform?\n"
            "A) Inputs\nB) Labels\nC) Files\nD) Pages\nAnswer: A\n"
            f"Source chunk: {documents[0]['chunk_id']}\n\n"
            "Question 3:\nHow does backpropagation update model weights?\n"
            "A) With gradients\nB) With pages\nC) With labels\nD) With files\n"
            "Answer: A\n"
            f"Source chunk: {documents[1]['chunk_id']}"
        )
        generator.client = SimpleNamespace(
            models=SimpleNamespace(
                generate_content=Mock(side_effect=[
                    SimpleNamespace(text=(
                        '{"subqueries": ["Neural networks", "backpropagation"], '
                        '"expansion_terms": ["weight optimization"]}'
                    )),
                    SimpleNamespace(text=generated_text),
                ])
            )
        )
        owner_document_ids = {document["document_id"] for document in documents}

        with patch(
            "quiz.quiz_generator.retrieve_relevant_chunks",
            return_value=documents,
        ) as retrieve:
            quiz_text = generator.generate_quiz(
                query="Neural networks and backpropagation",
                embedded_docs=documents,
                num_questions=3,
                selected_document_ids=owner_document_ids,
                user_id="quiz-session",
                retrieval_index=retrieval_index,
            )

        self.assertEqual(quiz_text.count("Question "), 2)
        self.assertNotIn("Source chunk:", quiz_text)
        self.assertIn("Question 2:", quiz_text)
        self.assertNotIn("A) Inputs", quiz_text.split("Question 2:")[1])
        self.assertEqual(
            retrieve.call_args.kwargs["dense_queries"],
            [
                "Neural networks and backpropagation",
                "Neural networks",
                "backpropagation",
            ],
        )
        self.assertEqual(
            retrieve.call_args.kwargs["bm25_queries"],
            [
                "Neural networks and backpropagation",
                "weight optimization",
                "Neural networks",
                "backpropagation",
            ],
        )
        self.assertEqual(retrieve.call_args.args[1], owner_document_ids)
        self.assertEqual(retrieve.call_args.args[2], "quiz-session")
        generated_quiz_prompt = generator.client.models.generate_content.call_args_list[
            -1
        ].kwargs["contents"]
        self.assertIn(documents[0]["text"], generated_quiz_prompt)
        self.assertIn(documents[1]["text"], generated_quiz_prompt)

    def test_existing_quiz_callers_use_bm25_with_selected_document_filter(self):
        selected = with_document_ids({
            "text": "CUDA kernels accelerate GPU matrix multiplication.",
            "embedding": [1.0, 0.0],
            "metadata": {"source": "pdf", "filename": "gpu.pdf", "page": 1},
        })
        unselected = with_document_ids({
            "text": "CUDA kernels execute in a shared visitor's unrelated file.",
            "embedding": [0.0, 1.0],
            "metadata": {"source": "pdf", "filename": "other.pdf", "page": 1},
        })
        documents = [selected, unselected]
        bm25_index = BM25Index(index_path=None)
        bm25_index.sync_documents(documents)
        generator = QuizGenerator.__new__(QuizGenerator)
        generator.model = "test-model"
        generator.client = SimpleNamespace(
            models=SimpleNamespace(
                generate_content=Mock(side_effect=[
                    SimpleNamespace(text='{"expansion_terms": ["GPU"]}'),
                    SimpleNamespace(text="Question 1:\nWhat do CUDA kernels accelerate?\nA) Matrix multiplication\nB) Files\nC) Pages\nD) Labels\nAnswer: A"),
                ])
            )
        )

        with patch(
            "quiz.quiz_generator.create_faiss_index",
            return_value=object(),
        ):
            with patch(
                "quiz.quiz_generator.retrieve_documents",
                return_value=[],
            ):
                generator.generate_quiz(
                    query="CUDA kernels",
                    embedded_docs=documents,
                    num_questions=1,
                    selected_document_ids={selected["document_id"]},
                    bm25_index=bm25_index,
                )

        quiz_prompt = generator.client.models.generate_content.call_args_list[
            -1
        ].kwargs["contents"]
        self.assertIn(selected["text"], quiz_prompt)
        self.assertNotIn(unselected["text"], quiz_prompt)

    def test_question_deduplication_drops_near_duplicates_from_different_chunks(self):
        text = (
            "Question 1:\nWhat is a neural network layer used to transform input signals?\n"
            "A) Inputs\nB) Labels\nC) Files\nD) Pages\nAnswer: A\n"
            "Source chunk: chunk_a\n\n"
            "Question 2:\nWhat are neural-network layers used for transforming input signals?\n"
            "A) Inputs\nB) Labels\nC) Files\nD) Pages\nAnswer: A\n"
            "Source chunk: chunk_b"
        )

        deduplicated = _deduplicate_quiz_questions(text, max_questions=5)

        self.assertEqual(deduplicated.count("Question "), 1)


class QAPipelineTests(unittest.TestCase):
    def _assert_conversational_message_skips_rag(self, message, expected_reply):
        document = make_document(
            "The source contains document-specific information.",
            "topic.pdf",
        )
        fake_client = SimpleNamespace(
            models=SimpleNamespace(generate_content=Mock())
        )

        with patch.object(qa_module, "client", fake_client):
            with patch.object(qa_module, "QueryRewriter") as rewrite:
                with patch.object(qa_module, "create_faiss_index") as create_index:
                    with patch.object(
                        qa_module, "retrieve_documents"
                    ) as dense_retrieve:
                        with patch.object(
                            qa_module, "retrieve_relevant_chunks"
                        ) as scoped_retrieve:
                            with patch.object(qa_module, "BM25Index") as bm25_index:
                                answer, sources = qa_module.qa_pipeline(
                                    message,
                                    [document],
                                )

        self.assertEqual(answer, expected_reply)
        self.assertEqual(sources, [])
        rewrite.assert_not_called()
        create_index.assert_not_called()
        dense_retrieve.assert_not_called()
        scoped_retrieve.assert_not_called()
        bm25_index.assert_not_called()
        fake_client.models.generate_content.assert_not_called()

    def test_greeting_gets_a_conversational_reply_without_rag(self):
        self._assert_conversational_message_skips_rag(
            "Good morning!",
            "Good morning! What would you like to learn about your uploaded documents?",
        )

    def test_thanks_gets_a_conversational_reply_without_rag(self):
        self._assert_conversational_message_skips_rag(
            "Thanks!",
            "You're welcome! What else would you like to explore in your documents?",
        )

    def test_greeting_prefix_with_document_question_uses_rag(self):
        query = "Hi, explain photosynthesis"
        document = with_document_ids(
            make_document(
                "Photosynthesis converts light energy into chemical energy.",
                "biology.pdf",
                page=3,
            )
        )
        rewrite_plan = QueryRewritePlan(
            original_query=query,
            subqueries=["photosynthesis light energy conversion"],
        )
        bm25_index = SimpleNamespace(
            sync_documents=Mock(),
            retrieve=Mock(return_value=[document]),
        )
        fake_client = SimpleNamespace(
            models=SimpleNamespace(
                generate_content=Mock(
                    return_value=SimpleNamespace(
                        text="Photosynthesis converts light into chemical energy."
                    )
                )
            )
        )

        with patch.object(qa_module, "client", fake_client):
            with patch.object(qa_module, "QueryRewriter") as rewriter:
                rewriter.return_value.rewrite.return_value = rewrite_plan
                with patch.object(
                    qa_module, "retrieve_documents", return_value=[document]
                ) as dense_retrieve:
                    answer, sources = qa_module.qa_pipeline(
                        query,
                        [document],
                        index=object(),
                        bm25_index=bm25_index,
                    )

        rewriter.return_value.rewrite.assert_called_once_with(
            query,
            conversation_history=None,
        )
        dense_retrieve.assert_called()
        bm25_index.retrieve.assert_called()
        fake_client.models.generate_content.assert_called_once()
        self.assertEqual(
            answer,
            "Photosynthesis converts light into chemical energy.",
        )
        self.assertEqual(sources[0]["document_id"], document["document_id"])

    def test_document_question_keeps_hybrid_retrieval_and_citations(self):
        pdf = make_document(
            "BM25 finds reciprocal rank fusion.",
            "topic.pdf",
            page=4,
        )
        pdf["embedding"] = [1.0, 0.0]
        youtube = {
            "text": "A video explaining rank fusion.",
            "embedding": [0.0, 1.0],
            "metadata": {
                "source": "youtube",
                "video_id": "lesson-1",
                "title": "Lesson",
                "link": "https://youtube.com/watch?v=lesson-1",
                "timestamp": "03:25",
            },
        }
        documents = [pdf, youtube]
        retrieval_index = SessionRetrievalIndex("qa-session")
        retrieval_index.sync_documents(documents)
        bm25_index = BM25Index(index_path=None)
        fake_client = SimpleNamespace(
            models=SimpleNamespace(
                generate_content=Mock(
                    return_value=SimpleNamespace(text="RRF combines ranked lists.")
                )
            )
        )

        with patch.object(qa_module, "client", fake_client):
            with patch.object(qa_module, "create_faiss_index", return_value=object()):
                with patch.object(
                    qa_module, "retrieve_documents", return_value=[youtube]
                ) as dense_retrieve:
                    with patch.object(
                        bm25_index,
                        "retrieve",
                        wraps=bm25_index.retrieve,
                    ) as bm25_retrieve:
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
                                "reciprocal rank fusion",
                                documents,
                                bm25_index=bm25_index,
                            )

        citation_types = {citation["type"] for citation in format_citations(sources)}
        self.assertEqual(answer, "RRF combines ranked lists.")
        dense_retrieve.assert_called()
        bm25_retrieve.assert_called()
        fake_client.models.generate_content.assert_called_once()
        self.assertEqual(citation_types, {"PDF", "YouTube"})
        self.assertEqual(
            next(doc for doc in sources if doc["metadata"]["source"] == "pdf")[
                "metadata"
            ]["page"],
            4,
        )

    def test_missing_retrieval_evidence_returns_fallback_without_answer_model(self):
        document = make_document("A short note about garden plants.", "garden.pdf")
        document["embedding"] = [1.0, 0.0]
        bm25_index = BM25Index(index_path=None)
        fake_client = SimpleNamespace(
            models=SimpleNamespace(generate_content=Mock())
        )

        with patch.object(qa_module, "client", fake_client):
            with patch.object(
                qa_module, "create_faiss_index", return_value=object()
            ):
                with patch.object(
                    qa_module, "retrieve_documents", return_value=[]
                ):
                    answer, sources = qa_module.qa_pipeline(
                        "Explain astronomy.",
                        [document],
                        bm25_index=bm25_index,
                    )

        self.assertEqual(
            answer,
            "I don't have enough information in the provided sources to answer this question.",
        )
        self.assertEqual(sources, [])
        fake_client.models.generate_content.assert_not_called()

    def test_original_question_and_history_reach_answer_generation(self):
        document = with_document_ids(
            make_document("Backpropagation applies the chain rule.", "math.pdf", page=6)
        )
        document["embedding"] = [1.0, 0.0]
        retrieval_index = SessionRetrievalIndex("qa-context-session")
        retrieval_index.sync_documents([document])
        original_query = "Why do we use the chain rule here?"
        history = [
            {
                "question": "Explain backpropagation.",
                "answer": "It computes gradients using the chain rule.",
            }
        ]
        rewrite_plan = QueryRewritePlan(
            original_query=original_query,
            contextual_query=(
                "Why is the chain rule used in backpropagation to calculate gradients?"
            ),
            expansion_terms=["gradient calculation"],
            subqueries=["How backpropagation calculates gradients"],
            conversation_context="User: Explain backpropagation.\n"
            "Assistant: It computes gradients using the chain rule.",
        )
        fake_client = SimpleNamespace(
            models=SimpleNamespace(
                generate_content=Mock(
                    return_value=SimpleNamespace(text="It calculates gradients.")
                )
            )
        )
        with patch.object(qa_module, "client", fake_client):
            with patch.object(qa_module, "QueryRewriter") as rewriter_class:
                rewriter_class.return_value.rewrite.return_value = rewrite_plan
                with patch.object(
                    qa_module,
                    "retrieve_relevant_chunks",
                    return_value=[document],
                ) as retrieve:
                    answer, sources = qa_module.qa_pipeline(
                        original_query,
                        [document],
                        selected_document_ids={document["document_id"]},
                        user_id="qa-context-session",
                        retrieval_index=retrieval_index,
                        conversation_history=history,
                    )

        self.assertEqual(answer, "It calculates gradients.")
        self.assertEqual(sources, [document])
        rewriter_class.assert_called_once_with(
            client=fake_client,
            model_name=qa_module.QUERY_REWRITE_MODEL,
        )
        self.assertEqual(
            fake_client.models.generate_content.call_args.kwargs["model"],
            qa_module.MODEL_NAME,
        )
        self.assertEqual(retrieve.call_args.args[0], original_query)
        self.assertEqual(
            retrieve.call_args.kwargs["dense_queries"],
            rewrite_plan.dense_queries,
        )
        self.assertEqual(
            retrieve.call_args.kwargs["bm25_queries"],
            rewrite_plan.bm25_queries,
        )
        self.assertEqual(
            rewriter_class.return_value.rewrite.call_args.kwargs[
                "conversation_history"
            ],
            history,
        )
        answer_prompt = fake_client.models.generate_content.call_args.kwargs[
            "contents"
        ]
        self.assertIn(original_query, answer_prompt)
        self.assertIn("Explain backpropagation.", answer_prompt)
        self.assertIn("follow-up refinements", answer_prompt)


if __name__ == "__main__":
    unittest.main()
