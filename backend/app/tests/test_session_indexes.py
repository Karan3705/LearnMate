import unittest
from unittest.mock import patch

from storage.session_indexes import get_session_indexes


class FakeRepository:
    def __init__(self):
        self.loaded_ids = []

    def load_documents(self, document_ids):
        self.loaded_ids.append(list(document_ids))
        return [
            {
                "document_id": document_id,
                "text": f"content for {document_id}",
                "embedding": [0.0],
                "metadata": {},
            }
            for document_id in document_ids
        ]


class FakeBM25Index:
    def __init__(self, index_path=None):
        self.documents = []

    def sync_documents(self, documents):
        self.documents = list(documents)


class SessionIndexTests(unittest.TestCase):
    def test_all_ready_visitor_documents_can_be_loaded_for_qa(self):
        first_id = "a" * 36
        second_id = "b" * 36
        processing_id = "c" * 36
        repository = FakeRepository()
        visitor_documents = [
            {"document_id": first_id, "status": "ready"},
            {"document_id": second_id, "status": "ready"},
            {"document_id": processing_id, "status": "processing"},
        ]
        ready_document_ids = [
            document["document_id"]
            for document in visitor_documents
            if document.get("status") == "ready"
        ]

        with patch(
            "storage.session_indexes.create_faiss_index",
            return_value=object(),
        ):
            with patch("storage.session_indexes.BM25Index", FakeBM25Index):
                documents, _, bm25_index = get_session_indexes(
                    repository,
                    "d" * 64,
                    ready_document_ids,
                    visitor_documents,
                    {},
                )

        self.assertEqual(repository.loaded_ids, [[first_id, second_id]])
        self.assertEqual(
            {document["document_id"] for document in documents},
            {first_id, second_id},
        )
        self.assertEqual(
            {document["document_id"] for document in bm25_index.documents},
            {first_id, second_id},
        )

    def test_only_selected_visitor_documents_are_loaded_and_indexed(self):
        selected_id = "a" * 36
        unselected_id = "b" * 36
        repository = FakeRepository()
        visitor_documents = [
            {"document_id": selected_id, "status": "ready"},
            {"document_id": unselected_id, "status": "ready"},
        ]
        faiss_index = object()

        with patch(
            "storage.session_indexes.create_faiss_index",
            return_value=faiss_index,
        ) as create_index:
            with patch(
                "storage.session_indexes.BM25Index",
                FakeBM25Index,
            ):
                documents, actual_index, bm25_index = get_session_indexes(
                    repository,
                    "c" * 64,
                    [selected_id],
                    visitor_documents,
                    {},
                )

        self.assertEqual(repository.loaded_ids, [[selected_id]])
        self.assertEqual([doc["document_id"] for doc in documents], [selected_id])
        self.assertIs(actual_index, faiss_index)
        self.assertEqual(
            [doc["document_id"] for doc in bm25_index.documents], [selected_id]
        )
        create_index.assert_called_once_with(documents)

    def test_rejects_ids_not_owned_by_the_visitor(self):
        repository = FakeRepository()

        with self.assertRaisesRegex(ValueError, "no longer available"):
            get_session_indexes(
                repository,
                "c" * 64,
                ["d" * 36],
                [{"document_id": "a" * 36, "status": "ready"}],
                {},
            )

        self.assertEqual(repository.loaded_ids, [])

    def test_index_cache_is_separated_by_visitor_scope(self):
        document_id = "a" * 36
        repository = FakeRepository()
        visitor_documents = [{"document_id": document_id, "status": "ready"}]
        cache = {}

        with patch(
            "storage.session_indexes.create_faiss_index",
            side_effect=[object(), object()],
        ) as create_index:
            with patch("storage.session_indexes.BM25Index", FakeBM25Index):
                get_session_indexes(
                    repository,
                    "b" * 64,
                    [document_id],
                    visitor_documents,
                    cache,
                )
                get_session_indexes(
                    repository,
                    "c" * 64,
                    [document_id],
                    visitor_documents,
                    cache,
                )

        self.assertEqual(len(repository.loaded_ids), 2)
        self.assertEqual(create_index.call_count, 2)


if __name__ == "__main__":
    unittest.main()
