import json
import unittest
from unittest.mock import patch

from storage.supabase_storage import SupabaseStorage


class SupabaseStorageTests(unittest.TestCase):
    def setUp(self):
        self.storage = SupabaseStorage(
            "https://example.supabase.co",
            "server-only-test-key",
        )
        self.scope = "a" * 64

    def test_storage_requires_https_except_for_local_development(self):
        with self.assertRaises(ValueError):
            SupabaseStorage("http://example.supabase.co", "key")

        local = SupabaseStorage("http://localhost:54321", "key")
        self.assertTrue(local.base_url.startswith("http://localhost:54321/"))

    def test_visitor_operations_reject_untrusted_scope_and_paths(self):
        with self.assertRaises(ValueError):
            self.storage.download_visitor_object("../other", "documents/a/file")
        with self.assertRaises(ValueError):
            self.storage.download_visitor_object(self.scope, "../other/file")

    def test_upload_is_scoped_and_uses_server_credentials(self):
        with patch.object(self.storage, "_request") as request:
            self.storage.upload_visitor_object(
                self.scope,
                "documents/doc-1/original.pdf",
                b"%PDF-1.7",
                "application/pdf",
            )

        args = request.call_args.args
        self.assertEqual(args[0], "POST")
        self.assertIn(f"visitors/{self.scope}/documents/doc-1/original.pdf", args[1])
        self.assertEqual(args[2], b"%PDF-1.7")
        self.assertEqual(args[3], "application/pdf")

    def test_recursive_listing_stays_inside_visitor_prefix(self):
        def fake_list(prefix):
            if prefix == f"visitors/{self.scope}":
                return [{"name": "documents", "id": None, "metadata": None}]
            if prefix == f"visitors/{self.scope}/documents":
                return [{"name": "doc-1", "id": None, "metadata": None}]
            if prefix == f"visitors/{self.scope}/documents/doc-1":
                return [
                    {
                        "name": "metadata.json",
                        "id": "object-id",
                        "metadata": {"size": 20},
                    }
                ]
            return []

        with patch.object(self.storage, "list_entries", side_effect=fake_list):
            keys = self.storage.list_visitor_objects(self.scope)

        self.assertEqual(
            keys,
            ["documents/doc-1/metadata.json"],
        )

    def test_removal_never_accepts_a_path_outside_the_visitor_prefix(self):
        with self.assertRaises(ValueError):
            self.storage.remove_visitor_objects(self.scope, ["../other/file"])

        with patch.object(self.storage, "_request") as request:
            self.storage.remove_visitor_objects(self.scope, ["documents/doc-1/a.json"])

        payload = json.loads(request.call_args.args[2])
        self.assertEqual(
            payload["prefixes"],
            [f"visitors/{self.scope}/documents/doc-1/a.json"],
        )


if __name__ == "__main__":
    unittest.main()
