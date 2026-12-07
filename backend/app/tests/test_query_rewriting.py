import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from google.genai.errors import ClientError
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
    def test_successful_rewrite_uses_current_default_and_compatible_config(self):
        client = SimpleNamespace(
            models=SimpleNamespace(
                generate_content=Mock(
                    return_value=SimpleNamespace(
                        text='{"subqueries":["CNN pooling layers"]}'
                    )
                )
            )
        )

        with patch.dict(os.environ, {"GEMINI_MODEL": ""}):
            rewriter = QueryRewriter(client=client)
        plan = rewriter.rewrite("Explain CNNs and pooling.")

        self.assertEqual(rewriter.model_name, "gemini-3.5-flash-lite")
        self.assertEqual(plan.subqueries, ["CNN pooling layers"])
        request = client.models.generate_content.call_args
        self.assertEqual(request.kwargs["model"], "gemini-3.5-flash-lite")
        generation_config = request.kwargs["config"]
        self.assertIsNone(generation_config.temperature)
        self.assertEqual(generation_config.max_output_tokens, 384)
        self.assertEqual(generation_config.response_mime_type, "application/json")
        self.assertEqual(generation_config.http_options.timeout, 8000)

    def test_configured_model_environment_value_is_preserved(self):
        with patch.dict(os.environ, {"GEMINI_MODEL": "configured-model"}):
            rewriter = QueryRewriter(client=object())

        self.assertEqual(rewriter.model_name, "configured-model")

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

    def test_empty_rewritten_query_is_ignored(self):
        for response_text in (
            '{"standalone_query":"   "}',
            '{"standalone_query":42}',
        ):
            with self.subTest(response_text=response_text):
                rewriter, client = make_rewriter(response_text)

                plan = rewriter.rewrite(
                    "Why do we use the chain rule here?",
                    conversation_history=[
                        {
                            "question": "Explain backpropagation.",
                            "answer": "It uses derivatives.",
                        }
                    ],
                )

                self.assertIsNone(plan.contextual_query)
                self.assertEqual(plan.dense_queries, [plan.original_query])
                client.models.generate_content.assert_called_once()

    def test_client_error_logs_sanitized_details_and_falls_back(self):
        api_key = "AIzaSyA123456789012345678901234567890"
        error = ClientError(
            400,
            {
                "error": {
                    "status": "INVALID_ARGUMENT",
                    "message": (
                        f"Unsupported temperature; api_key={api_key}; "
                        f"Authorization: Bearer sensitive-token; {'x' * 400}"
                    ),
                }
            },
        )
        client = SimpleNamespace(
            models=SimpleNamespace(generate_content=Mock(side_effect=error))
        )
        rewriter = QueryRewriter(client=client)

        with self.assertLogs("rag.query_rewriting", level="WARNING") as logs:
            plan = rewriter.rewrite("How do CNNs extract features?")

        self.assertEqual(plan.dense_queries, [plan.original_query])
        self.assertEqual(plan.bm25_queries, [plan.original_query])
        log_message = logs.records[0].getMessage()
        self.assertIn("exception=ClientError", log_message)
        self.assertIn("status=INVALID_ARGUMENT", log_message)
        self.assertIn("code=400", log_message)
        self.assertIn("Unsupported temperature", log_message)
        self.assertNotIn(api_key, log_message)
        self.assertNotIn("sensitive-token", log_message)
        self.assertLessEqual(len(logs.records[0].args[3]), 300)

    def test_gemini_exception_falls_back_to_original_query(self):
        client = SimpleNamespace(
            models=SimpleNamespace(
                generate_content=Mock(side_effect=TimeoutError("timeout"))
            )
        )
        rewriter = QueryRewriter(client=client)

        with self.assertLogs("rag.query_rewriting", level="WARNING") as logs:
            plan = rewriter.rewrite("How do CNNs extract features?")

        self.assertEqual(plan.dense_queries, [plan.original_query])
        self.assertEqual(plan.bm25_queries, [plan.original_query])
        client.models.generate_content.assert_called_once()
        self.assertIn("exception=TimeoutError", logs.output[0])
        self.assertIn("message=timeout", logs.output[0])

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
