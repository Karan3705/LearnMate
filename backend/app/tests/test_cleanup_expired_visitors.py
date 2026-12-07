import json
import unittest
from datetime import datetime, timedelta, timezone

from storage.cleanup_expired_visitors import cleanup_expired_visitors
from storage.supabase_storage import SupabaseStorageError


class FakeStorage:
    def __init__(self, visitors):
        self.visitors = visitors
        self.deleted = []

    def list_entries(self, prefix):
        return [{"name": scope} for scope in self.visitors]

    def download_visitor_object(self, scope, path):
        if path not in self.visitors[scope]:
            raise SupabaseStorageError("visitor.json is missing")
        return self.visitors[scope][path]

    def delete_visitor(self, scope):
        self.deleted.append(scope)
        del self.visitors[scope]

    def list_visitor_objects(self, scope):
        return list(self.visitors.get(scope, {}))


class CleanupExpiredVisitorsTests(unittest.TestCase):
    def test_deletes_only_visitors_at_least_30_days_inactive(self):
        now = datetime(2026, 3, 16, tzinfo=timezone.utc)
        expired_scope = "a" * 64
        active_scope = "b" * 64
        storage = FakeStorage({
            expired_scope: {
                "visitor.json": json.dumps({
                    "last_active_at": (now - timedelta(days=30)).isoformat()
                }).encode()
            },
            active_scope: {
                "visitor.json": json.dumps({
                    "last_active_at": (now - timedelta(days=29)).isoformat()
                }).encode()
            },
        })

        result = cleanup_expired_visitors(storage, now)

        self.assertEqual(result, {"deleted": 1, "errors": []})
        self.assertEqual(storage.deleted, [expired_scope])
        self.assertIn(active_scope, storage.visitors)

    def test_keeps_malformed_activity_and_reports_it(self):
        scope = "c" * 64
        storage = FakeStorage({
            scope: {"visitor.json": b'{"last_active_at":"not-a-date"}'}
        })

        result = cleanup_expired_visitors(
            storage, datetime(2026, 3, 16, tzinfo=timezone.utc)
        )

        self.assertEqual(result["deleted"], 0)
        self.assertEqual(storage.deleted, [])
        self.assertIn(scope, result["errors"][0])

    def test_reports_unverifiable_visitors_without_deleting_them(self):
        scope = "d" * 64
        storage = FakeStorage({scope: {}})

        result = cleanup_expired_visitors(
            storage, datetime(2026, 3, 16, tzinfo=timezone.utc)
        )

        self.assertEqual(result["deleted"], 0)
        self.assertEqual(storage.deleted, [])
        self.assertTrue(result["errors"])


if __name__ == "__main__":
    unittest.main()
