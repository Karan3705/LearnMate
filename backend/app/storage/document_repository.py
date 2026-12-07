import gzip
import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional

from storage.supabase_storage import SupabaseStorage, SupabaseStorageError


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _document_id(value: str) -> str:
    try:
        return str(uuid.UUID(value))
    except (ValueError, TypeError, AttributeError) as error:
        raise ValueError("Invalid document ID") from error


class VisitorDocumentRepository:
    """Persist source documents and embedded chunks within one visitor scope."""

    def __init__(self, storage: SupabaseStorage, scope: str) -> None:
        self.storage = storage
        self.scope = scope

    @staticmethod
    def new_document_id() -> str:
        return str(uuid.uuid4())

    def _document_prefix(self, document_id: str) -> str:
        return f"documents/{_document_id(document_id)}"

    def list_documents(self) -> List[Dict[str, Any]]:
        prefix = f"visitors/{self.scope}/documents"
        entries = self.storage.list_entries(prefix)
        documents = []
        for entry in entries:
            candidate = entry.get("name")
            if not isinstance(candidate, str) or entry.get("id") is not None:
                continue
            try:
                document_id = _document_id(candidate)
            except ValueError:
                continue
            metadata = self._read_metadata(document_id)
            if metadata.get("document_id") != document_id:
                raise SupabaseStorageError(
                    f"Document metadata does not match stored ID: {document_id}"
                )
            documents.append(metadata)
        return sorted(
            documents,
            key=lambda item: (item.get("created_at", ""), item["document_id"]),
            reverse=True,
        )

    def _read_metadata(self, document_id: str) -> Dict[str, Any]:
        raw = self.storage.download_visitor_object(
            self.scope, f"{self._document_prefix(document_id)}/metadata.json"
        )
        try:
            metadata = json.loads(raw)
        except json.JSONDecodeError as error:
            raise SupabaseStorageError(
                f"Stored metadata is invalid for document {document_id}"
            ) from error
        if not isinstance(metadata, dict):
            raise SupabaseStorageError(
                f"Stored metadata is invalid for document {document_id}"
            )
        return metadata

    def _write_metadata(self, document_id: str, metadata: Dict[str, Any]) -> None:
        self.storage.upload_visitor_object(
            self.scope,
            f"{self._document_prefix(document_id)}/metadata.json",
            json.dumps(metadata, ensure_ascii=False).encode("utf-8"),
            "application/json",
            upsert=True,
        )

    def load_document(self, document_id: str) -> List[Dict[str, Any]]:
        document_id = _document_id(document_id)
        metadata = self._read_metadata(document_id)
        if metadata.get("document_id") != document_id or metadata.get("status") != "ready":
            raise ValueError("Document is unavailable")

        prefix = self._document_prefix(document_id)
        compressed_chunks = self.storage.download_visitor_object(
            self.scope, f"{prefix}/chunks.jsonl.gz"
        )
        try:
            decoded = gzip.decompress(compressed_chunks).decode("utf-8")
            documents = [json.loads(line) for line in decoded.splitlines() if line]
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise SupabaseStorageError(
                f"Stored chunks are invalid for document {document_id}"
            ) from error

        if not isinstance(documents, list):
            raise SupabaseStorageError(
                f"Stored chunks are invalid for document {document_id}"
            )
        for document in documents:
            if (
                not isinstance(document, dict)
                or document.get("document_id") != document_id
                or not isinstance(document.get("embedding"), list)
                or not isinstance(document.get("text"), str)
                or not isinstance(document.get("metadata"), dict)
            ):
                raise SupabaseStorageError(
                    f"Stored chunk ownership or format is invalid for document {document_id}"
                )
        return documents

    def load_documents(self, document_ids: Iterable[str]) -> List[Dict[str, Any]]:
        selected_ids = list(dict.fromkeys(_document_id(value) for value in document_ids))
        documents: List[Dict[str, Any]] = []
        for document_id in selected_ids:
            documents.extend(self.load_document(document_id))
        return documents

    def save_document(
        self,
        document_id: str,
        chunks: List[Dict[str, Any]],
        filename: str,
        source_type: str,
        original_pdf: Optional[bytes] = None,
        source_url: Optional[str] = None,
        title: Optional[str] = None,
        content_sha256: Optional[str] = None,
        max_total_bytes: Optional[int] = None,
    ) -> Dict[str, Any]:
        document_id = _document_id(document_id)
        if source_type not in ("pdf", "youtube"):
            raise ValueError("Unsupported document source type")
        if source_type == "pdf" and original_pdf is None:
            raise ValueError("The original PDF is required")
        if not chunks:
            raise ValueError("Cannot persist a document without chunks")

        persisted_chunks = []
        for chunk in chunks:
            if chunk.get("document_id") != document_id:
                raise ValueError("Chunk document ID does not match its owner")
            persisted_chunks.append(
                {
                    "document_id": document_id,
                    "chunk_id": chunk.get("chunk_id"),
                    "text": chunk.get("text"),
                    "embedding": chunk.get("embedding"),
                    "metadata": chunk.get("metadata"),
                }
            )

        chunks_jsonl = "".join(
            json.dumps(chunk, ensure_ascii=False, separators=(",", ":")) + "\n"
            for chunk in persisted_chunks
        ).encode("utf-8")
        compressed_chunks = gzip.compress(chunks_jsonl)
        metadata: Dict[str, Any] = {
            "document_id": document_id,
            "filename": filename,
            "source_type": source_type,
            "source_url": source_url,
            "title": title,
            "content_sha256": content_sha256,
            "created_at": _utc_now(),
            "status": "ready",
            "chunk_count": len(persisted_chunks),
            "embedding_model": "all-MiniLM-L6-v2",
            "embedding_dimension": len(persisted_chunks[0]["embedding"]),
            "storage_bytes": 0,
        }
        base_bytes = len(compressed_chunks) + (len(original_pdf) if original_pdf else 0)
        metadata_bytes = b""
        for _ in range(3):
            metadata["storage_bytes"] = base_bytes + len(
                json.dumps(metadata, ensure_ascii=False).encode("utf-8")
            )
            metadata_bytes = json.dumps(metadata, ensure_ascii=False).encode("utf-8")
        if max_total_bytes is not None:
            if max_total_bytes <= 0:
                raise ValueError("Visitor storage quota must be positive")
            if self.visitor_storage_bytes() + base_bytes + len(metadata_bytes) > max_total_bytes:
                raise ValueError("Visitor storage quota of 100 MB would be exceeded.")

        prefix = self._document_prefix(document_id)
        uploaded_paths = []
        try:
            if original_pdf is not None:
                path = f"{prefix}/original.pdf"
                uploaded_paths.append(path)
                self.storage.upload_visitor_object(
                    self.scope, path, original_pdf, "application/pdf"
                )

            chunks_path = f"{prefix}/chunks.jsonl.gz"
            uploaded_paths.append(chunks_path)
            self.storage.upload_visitor_object(
                self.scope, chunks_path, compressed_chunks, "application/gzip"
            )

            metadata_path = f"{prefix}/metadata.json"
            uploaded_paths.append(metadata_path)
            self.storage.upload_visitor_object(
                self.scope,
                metadata_path,
                metadata_bytes,
                "application/json",
            )
        except Exception as error:
            try:
                self.storage.remove_visitor_objects(self.scope, uploaded_paths)
            except Exception as cleanup_error:
                raise SupabaseStorageError(
                    f"Document upload failed and partial-object cleanup also failed: "
                    f"{cleanup_error}"
                ) from error
            raise

        return metadata

    def delete_document(self, document_id: str) -> None:
        document_id = _document_id(document_id)
        metadata = self._read_metadata(document_id)
        if metadata.get("document_id") != document_id:
            raise ValueError("Document is not owned by this visitor")

        prefix = self._document_prefix(document_id)
        metadata["status"] = "deleting"
        metadata["updated_at"] = _utc_now()
        self._write_metadata(document_id, metadata)

        object_paths = self.storage.list_visitor_objects(self.scope, prefix)
        relative_paths = [
            path
            for path in object_paths
            if path.startswith(prefix + "/")
        ]
        metadata_path = f"{prefix}/metadata.json"
        if metadata_path in relative_paths:
            relative_paths.remove(metadata_path)
        try:
            self.storage.remove_visitor_objects(self.scope, relative_paths)
        except Exception as error:
            metadata["status"] = "delete_failed"
            metadata["updated_at"] = _utc_now()
            try:
                self._write_metadata(document_id, metadata)
            except Exception as metadata_error:
                raise SupabaseStorageError(
                    "Document deletion failed and its retry status could not be saved."
                ) from error
            raise
        self.storage.remove_visitor_objects(self.scope, [metadata_path])

    def visitor_storage_bytes(self) -> int:
        return sum(
            int(item.get("size") or 0)
            for item in self.storage.list_visitor_entries(self.scope)
        )
