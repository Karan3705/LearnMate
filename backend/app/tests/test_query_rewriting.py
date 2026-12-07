import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from rag.query_rewriting import QueryRewriteConfig, QueryRewriter


def make_rewriter(response_text, config=None):
    client = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=Mock(
                return_value=SimpleNamespace(text=response_text)
            )
        )
    )
    return QueryRewriter(client=client, config=config), client


class QueryRewriterTests(unittest.TestCase):
    def test_follow_up_uses_recent_history_for_standalone_dense_query(self):
        rewriter, client = make_rewriter(
            '{"standalone_query": "Why the chain rule computes gradients '
            'during backpropagation in neural networks?"}'
        )

        plan = rewriter.rewrite(
            "Why do we use the chain rule here?",
            conversation_history=[
                {
                    "question": "Explain backpropagation.",
                    "answer": "It computes gradients with the chain rule.",
                }
            ],
        )

        self.assertEqual(
            plan.dense_queries,
            [
                "Why do we use the chain rule here?",
                "Why the chain rule computes gradients during backpropagation in neural networks?",
            ],
        )
        self.assertEqual(plan.bm25_queries, [plan.original_query])
        self.assertIn("Explain backpropagation.", plan.conversation_context)
        self.assertEqual(client.models.generate_content.call_count, 1)

    def test_detail_only_follow_up_resolves_previous_cnn_topic(self):
        rewritten = (
            "Explain Convolutional Neural Networks (CNNs) in detail, including "
            "their architecture, convolution layers, filters, feature maps, "
            "pooling layers, and applications."
        )
        rewriter, client = make_rewriter(
            json.dumps({"standalone_query": rewritten})
        )

        plan = rewriter.rewrite(
            "Write only in detail.",
            conversation_history=[
                {
                    "question": "What is CNN?",
                    "answer": "A CNN is a neural network commonly used for images.",
                }
            ],
        )

        self.assertEqual(plan.contextual_query, rewritten)
        self.assertEqual(plan.dense_queries[0], "Write only in detail.")
        self.assertIn("CNNs", plan.dense_queries[1])
        self.assertIn("What is CNN?", plan.conversation_context)
        self.assertEqual(client.models.generate_content.call_count, 1)

    def test_detail_only_query_without_history_keeps_original(self):
        rewriter, client = make_rewriter("{}")

        plan = rewriter.rewrite("Write only in detail.")

        self.assertEqual(plan.dense_queries, ["Write only in detail."])
        self.assertEqual(plan.bm25_queries, ["Write only in detail."])
        self.assertEqual(plan.conversation_context, "")
        client.models.generate_content.assert_not_called()

    def test_follow_up_without_history_skips_gemini_and_keeps_original(self):
        rewriter, client = make_rewriter("{}")

        plan = rewriter.rewrite("Why do we use the chain rule here?")

        self.assertEqual(plan.dense_queries, [plan.original_query])
        self.assertEqual(plan.bm25_queries, [plan.original_query])
        client.models.generate_content.assert_not_called()

    def test_history_is_limited_to_configured_recent_messages(self):
        config = QueryRewriteConfig(max_conversation_messages=2)
        rewriter, _ = make_rewriter(
            '{"standalone_query": "What does backpropagation use?"}',
            config=config,
        )

        plan = rewriter.rewrite(
            "Why do we use it?",
            conversation_history=[
                {"question": "Old question", "answer": "Old answer"},
                {"question": "Recent question", "answer": "Recent answer"},
            ],
        )

        self.assertNotIn("Old question", plan.conversation_context)
        self.assertIn("Recent question", plan.conversation_context)
        self.assertIn("Recent answer", plan.conversation_context)

    def test_acronym_expansion_stays_separate_from_original_query(self):
        rewriter, _ = make_rewriter(
            '{"expansion_terms": ["convolutional neural network", '
            '"feature extraction", "image filters"]}'
        )

        plan = rewriter.rewrite("How do CNNs extract image features?")

        self.assertEqual(plan.dense_queries, [plan.original_query])
        self.assertEqual(
            plan.bm25_queries,
            [
                plan.original_query,
                "convolutional neural network",
                "feature extraction",
                "image filters",
            ],
        )

    def test_expansion_count_obeys_configured_limit(self):
        config = QueryRewriteConfig(max_expansion_terms=2)
        rewriter, _ = make_rewriter(
            '{"expansion_terms": ["term one", "term two", "term three"]}',
            config=config,
        )

        plan = rewriter.rewrite("How do CNNs extract features?")

        self.assertEqual(
            plan.expansion_terms,
            ["term one", "term two"],
        )

    def test_simple_query_is_not_decomposed_or_sent_to_gemini(self):
        rewriter, client = make_rewriter("{}")

        plan = rewriter.rewrite("What is photosynthesis?")

        self.assertEqual(plan.dense_queries, [plan.original_query])
        self.assertEqual(plan.subqueries, [])
        client.models.generate_content.assert_not_called()

    def test_compound_query_is_decomposed_and_bounded(self):
        rewriter, _ = make_rewriter(
            '{"subqueries": ["How CNN convolution layers extract image features", '
            '"Why pooling reduces spatial dimensions", '
            '"How pooling preserves dominant features", "unrequested fourth query"]}',
            config=QueryRewriteConfig(max_subqueries=3),
        )

        plan = rewriter.rewrite(
            "Explain how CNNs extract features and why pooling is used."
        )

        self.assertEqual(len(plan.subqueries), 3)
        self.assertEqual(plan.dense_queries[0], plan.original_query)
        self.assertIn(plan.subqueries[0], plan.dense_queries)
        self.assertIn(plan.subqueries[0], plan.bm25_queries)

    def test_invalid_gemini_response_falls_back_to_original_with_context(self):
        rewriter, client = make_rewriter("not json")

        plan = rewriter.rewrite(
            "Why do we use the chain rule here?",
            conversation_history=[
                {"question": "Explain backpropagation.", "answer": "It uses derivatives."}
            ],
        )

        self.assertEqual(plan.dense_queries, [plan.original_query])
        self.assertEqual(plan.bm25_queries, [plan.original_query])
        self.assertIn("Explain backpropagation.", plan.conversation_context)
        self.assertEqual(client.models.generate_content.call_count, 1)

    def test_gemini_exception_falls_back_to_original_query(self):
        client = SimpleNamespace(
            models=SimpleNamespace(
                generate_content=Mock(side_effect=TimeoutError("timeout"))
            )
        )
        rewriter = QueryRewriter(client=client)

        plan = rewriter.rewrite("How do CNNs extract features?")

        self.assertEqual(plan.dense_queries, [plan.original_query])
        self.assertEqual(plan.bm25_queries, [plan.original_query])
        client.models.generate_content.assert_called_once()

    def test_topic_mode_does_not_use_conversational_context(self):
        rewriter, client = make_rewriter(
            '{"subqueries": ["OS process management and CPU scheduling", '
            '"OS memory management and virtual memory", '
            '"OS file systems, synchronization, and deadlocks"]}'
        )

        plan = rewriter.rewrite(
            "Operating Systems",
            conversation_history=[
                {"question": "Explain Linux.", "answer": "Linux is an OS."}
            ],
            topic_mode=True,
        )

        self.assertEqual(plan.conversation_context, "")
        self.assertIsNone(plan.contextual_query)
        self.assertEqual(len(plan.subqueries), 3)
        self.assertEqual(client.models.generate_content.call_count, 1)


if __name__ == "__main__":
    unittest.main()
