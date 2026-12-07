import json
import unittest
import uuid

from storage.document_repository import VisitorDocumentRepository


class MemoryStorage:
    def __init__(self):
        self.objects = {}
        self.fail_upload_number = None
        self.upload_count = 0

    def upload_visitor_object(
        self, scope, relative_path, data, content_type, upsert=False
    ):
        self.upload_count += 1
        if self.upload_count == self.fail_upload_number:
            raise RuntimeError("simulated upload failure")
        key = (scope, relative_path)
        if key in self.objects and not upsert:
            raise RuntimeError("object already exists")
        self.objects[key] = bytes(data)

    def download_visitor_object(self, scope, relative_path):
        return self.objects[(scope, relative_path)]

    def list_entries(self, prefix, limit=100):
        entries = {}
        prefix = prefix.rstrip("/")
        for (scope, path), data in self.objects.items():
            full_path = f"visitors/{scope}/{path}"
            if not full_path.startswith(prefix + "/"):
                continue
            rest = full_path[len(prefix) + 1 :]
            name, separator, remainder = rest.partition("/")
            if separator:
                entries[name] = {"name": name, "id": None, "metadata": None}
            else:
                entries[name] = {
                    "name": name,
                    "id": "object",
                    "metadata": {"size": len(data)},
                }
        return list(entries.values())

    def list_visitor_entries(self, scope, relative_prefix=""):
        prefix = relative_prefix.rstrip("/")
        files = []
        for object_scope, path in self.objects:
            if object_scope == scope and (not prefix or path.startswith(prefix + "/")):
                files.append(
                    {
                        "path": path,
                        "size": len(self.objects[(object_scope, path)]),
                    }
                )
        return files

    def list_visitor_objects(self, scope, relative_prefix=""):
        return [
            item["path"]
            for item in self.list_visitor_entries(scope, relative_prefix)
        ]

    def remove_visitor_objects(self, scope, relative_paths):
        for path in relative_paths:
            self.objects.pop((scope, path), None)


class VisitorDocumentRepositoryTests(unittest.TestCase):
    def setUp(self):
        self.storage = MemoryStorage()
        self.scope_a = "a" * 64
        self.scope_b = "b" * 64
        self.repo_a = VisitorDocumentRepository(self.storage, self.scope_a)
        self.repo_b = VisitorDocumentRepository(self.storage, self.scope_b)

    def _chunk(self, document_id, text):
        return {
            "document_id": document_id,
            "chunk_id": f"chunk-{document_id}",
            "text": text,
            "embedding": [0.1, 0.2, 0.3],
            "metadata": {"source": "pdf", "filename": "same-name.pdf", "page": 1},
        }

    def test_same_named_documents_are_isolated_by_visitor_prefix(self):
        doc_a = str(uuid.uuid4())
        doc_b = str(uuid.uuid4())
        self.repo_a.save_document(
            doc_a, [self._chunk(doc_a, "Visitor A text")], "same-name.pdf", "pdf",
            original_pdf=b"%PDF-A",
        )
        self.repo_b.save_document(
            doc_b, [self._chunk(doc_b, "Visitor B text")], "same-name.pdf", "pdf",
            original_pdf=b"%PDF-B",
        )

        self.assertEqual(self.repo_a.load_documents([doc_a])[0]["text"], "Visitor A text")
        self.assertEqual(self.repo_b.load_documents([doc_b])[0]["text"], "Visitor B text")
        self.assertEqual(self.repo_a.list_documents()[0]["filename"], "same-name.pdf")
        self.assertEqual(self.repo_b.list_documents()[0]["filename"], "same-name.pdf")

    def test_delete_removes_only_the_current_visitors_document_objects(self):
        doc_a = str(uuid.uuid4())
        doc_b = str(uuid.uuid4())
        self.repo_a.save_document(
            doc_a, [self._chunk(doc_a, "A")], "a.pdf", "pdf", original_pdf=b"%PDF-A"
        )
        self.repo_b.save_document(
            doc_b, [self._chunk(doc_b, "B")], "b.pdf", "pdf", original_pdf=b"%PDF-B"
        )

        self.repo_a.delete_document(doc_a)

        self.assertEqual(self.repo_a.list_documents(), [])
        self.assertEqual(self.repo_b.load_documents([doc_b])[0]["text"], "B")

    def test_failed_upload_rolls_back_partial_objects(self):
        document_id = str(uuid.uuid4())
        self.storage.fail_upload_number = 2

        with self.assertRaisesRegex(RuntimeError, "simulated upload failure"):
            self.repo_a.save_document(
                document_id,
                [self._chunk(document_id, "A")],
                "a.pdf",
                "pdf",
                original_pdf=b"%PDF-A",
            )

        self.assertEqual(self.storage.objects, {})

    def test_document_ids_are_validated_before_storage_access(self):
        with self.assertRaises(ValueError):
            self.repo_a.load_document("../other-visitor")


if __name__ == "__main__":
    unittest.main()
