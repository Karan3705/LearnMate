import hashlib
import json
from typing import Any, Dict


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def get_document_id(document: Dict[str, Any]) -> str:
    """Return a stable ID for a source document using its source metadata."""
    metadata = document.get("metadata") or {}
    source = str(metadata.get("source", "unknown")).casefold()

    identity_keys = (
        ("filename", "file_name", "file")
        if source == "pdf"
        else ("video_id", "video_url", "link", "url")
    )
    identity = next(
        (metadata[key] for key in identity_keys if metadata.get(key)),
        None,
    )
    if identity is None:
        identity = {
            key: value
            for key, value in metadata.items()
            if key not in {"page", "timestamp", "timestamp_seconds", "chunk_end_timestamp"}
        }

    digest = hashlib.sha256(
        _canonical_json({"source": source, "identity": identity}).encode("utf-8")
    ).hexdigest()
    return f"doc_{digest}"


def get_chunk_id(document: Dict[str, Any]) -> str:
    """Return the existing chunk ID or derive one deterministically."""
    chunk_id = document.get("chunk_id")
    if chunk_id:
        return str(chunk_id)

    metadata = document.get("metadata") or {}
    digest_input = {
        "document_id": document.get("document_id") or get_document_id(document),
        "metadata": metadata,
        "text": document.get("text", ""),
    }
    digest = hashlib.sha256(_canonical_json(digest_input).encode("utf-8")).hexdigest()
    return f"chunk_{digest}"


def with_document_ids(document: Dict[str, Any]) -> Dict[str, Any]:
    """Copy a chunk and attach stable document and chunk IDs."""
    identified = dict(document)
    identified["document_id"] = str(
        document.get("document_id") or get_document_id(document)
    )
    identified["chunk_id"] = get_chunk_id(identified)
    return identified
