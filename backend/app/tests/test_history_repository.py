import unittest

from storage.history_repository import (
    MAX_VISITOR_STORAGE_BYTES,
    VisitorHistoryRepository,
)
from storage.supabase_storage import SupabaseStorageError


class FakeStorage:
    def __init__(self):
        self.objects = {}

    def upload_visitor_object(
        self, scope, path, data, content_type, upsert=False
    ):
        key = (scope, path)
        if key in self.objects and not upsert:
            raise AssertionError("Unexpected object overwrite")
        self.objects[key] = data

    def download_visitor_object(self, scope, path):
        return self.objects[(scope, path)]

    def list_visitor_objects(self, scope, prefix=""):
        return sorted(
            path
            for (object_scope, path) in self.objects
            if object_scope == scope and path.startswith(prefix)
        )

    def list_visitor_entries(self, scope):
        return [
            {"path": path, "size": len(data)}
            for (object_scope, path), data in self.objects.items()
            if object_scope == scope
        ]

    def remove_visitor_objects(self, scope, paths):
        for path in paths:
            self.objects.pop((scope, path), None)


class VisitorHistoryRepositoryTests(unittest.TestCase):
    def test_histories_are_scoped_and_quizzes_keep_attempts(self):
        storage = FakeStorage()
        visitor_a = VisitorHistoryRepository(storage, "a" * 64)
        visitor_b = VisitorHistoryRepository(storage, "b" * 64)
        first = visitor_a.save_qa_turn("Question", "Answer", [])
        quiz = visitor_a.save_quiz({"topic": "CNN", "attempts": []})
        quiz["attempts"].append({"result": {"score": 1, "total": 1}})
        visitor_a.save_quiz(quiz)

        self.assertEqual(visitor_a.load_qa_history(), [first])
        self.assertEqual(visitor_b.load_qa_history(), [])
        self.assertEqual(visitor_b.load_quizzes(), [])
        self.assertEqual(len(visitor_a.load_quizzes()[0]["attempts"]), 1)

    def test_history_writes_respect_visitor_storage_quota(self):
        storage = FakeStorage()
        storage.objects[("a" * 64, "documents/large.bin")] = b"x" * (
            MAX_VISITOR_STORAGE_BYTES - 1
        )
        repository = VisitorHistoryRepository(storage, "a" * 64)

        with self.assertRaisesRegex(SupabaseStorageError, "100 MB"):
            repository.save_qa_turn("Question", "Answer", [])

    def test_explicit_quiz_id_upserts_without_growing_existing_bytes(self):
        storage = FakeStorage()
        repository = VisitorHistoryRepository(storage, "a" * 64)
        quiz = repository.save_quiz({"quiz_id": "d" * 32, "topic": "CNN"})
        quiz["attempts"] = [{"result": {"score": 1, "total": 1}}]

        updated = repository.save_quiz(quiz)

        self.assertEqual(updated["quiz_id"], quiz["quiz_id"])
        self.assertEqual(len(repository.load_quizzes()), 1)
        self.assertEqual(
            repository.load_quizzes()[0]["attempts"][0]["result"]["score"], 1
        )


if __name__ == "__main__":
    unittest.main()
