import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List

from storage.supabase_storage import SupabaseStorage, SupabaseStorageError

MAX_VISITOR_STORAGE_BYTES = 100 * 1024 * 1024


def _read_json(raw: bytes, description: str) -> Dict[str, Any]:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as error:
        raise SupabaseStorageError(f"Stored {description} is invalid JSON") from error
    if not isinstance(value, dict):
        raise SupabaseStorageError(f"Stored {description} has an invalid shape")
    return value


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class VisitorHistoryRepository:
    """Persist Q&A turns and quiz attempts for one visitor."""

    def __init__(self, storage: SupabaseStorage, scope: str) -> None:
        self.storage = storage
        self.scope = scope

    def _ensure_quota(self, relative_path: str, payload: bytes) -> None:
        entries = self.storage.list_visitor_entries(self.scope)
        used_bytes = sum(int(entry.get("size") or 0) for entry in entries)
        existing_bytes = sum(
            int(entry.get("size") or 0)
            for entry in entries
            if entry.get("path") == relative_path
        )
        if used_bytes - existing_bytes + len(payload) > MAX_VISITOR_STORAGE_BYTES:
            raise SupabaseStorageError(
                "Visitor storage quota of 100 MB would be exceeded."
            )

    def save_qa_turn(
        self, question: str, answer: str, sources: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        turn = {
            "turn_id": str(uuid.uuid4()),
            "created_at": _utc_now(),
            "question": question,
            "answer": answer,
            "sources": sources,
        }
        relative_path = f"history/qa/{turn['turn_id']}.json"
        payload = json.dumps(turn, ensure_ascii=False).encode("utf-8")
        self._ensure_quota(relative_path, payload)
        self.storage.upload_visitor_object(
            self.scope,
            relative_path,
            payload,
            "application/json",
        )
        return turn

    def load_qa_history(self) -> List[Dict[str, Any]]:
        return self._load_history("history/qa", "Q&A turn")

    def clear_qa_history(self) -> None:
        keys = self.storage.list_visitor_objects(self.scope, "history/qa")
        self.storage.remove_visitor_objects(self.scope, keys)

    def save_quiz(self, quiz: Dict[str, Any]) -> Dict[str, Any]:
        quiz_id = quiz.get("quiz_id")
        try:
            quiz_id = str(uuid.UUID(quiz_id)) if quiz_id else str(uuid.uuid4())
        except (ValueError, TypeError, AttributeError) as error:
            raise ValueError("Invalid quiz ID") from error

        record = dict(quiz)
        record["quiz_id"] = quiz_id
        record["updated_at"] = _utc_now()
        if "created_at" not in record:
            record["created_at"] = record["updated_at"]
        relative_path = f"history/quizzes/{quiz_id}.json"
        payload = json.dumps(record, ensure_ascii=False).encode("utf-8")
        self._ensure_quota(relative_path, payload)
        self.storage.upload_visitor_object(
            self.scope,
            relative_path,
            payload,
            "application/json",
            upsert=True,
        )
        return record

    def load_quizzes(self) -> List[Dict[str, Any]]:
        return self._load_history("history/quizzes", "quiz history")

    def _load_history(
        self, relative_prefix: str, description: str
    ) -> List[Dict[str, Any]]:
        records = []
        for path in self.storage.list_visitor_objects(self.scope, relative_prefix):
            if not path.endswith(".json"):
                continue
            record = _read_json(
                self.storage.download_visitor_object(self.scope, path), description
            )
            records.append(record)
        return sorted(
            records,
            key=lambda record: (
                record.get("created_at", ""),
                record.get("turn_id", record.get("quiz_id", "")),
            ),
        )
