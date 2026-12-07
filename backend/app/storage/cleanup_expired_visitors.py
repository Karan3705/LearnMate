import json
import re
import sys
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from storage.supabase_storage import SupabaseStorage, SupabaseStorageError


RETENTION_DAYS = 30
_VISITOR_SCOPE = re.compile(r"[a-f0-9]{64}\Z")


def cleanup_expired_visitors(
    storage: SupabaseStorage,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Physically delete visitors whose last activity is at least 30 days old."""
    current_time = now or datetime.now(timezone.utc)
    if current_time.tzinfo is None:
        raise ValueError("Cleanup time must include a timezone.")
    cutoff = current_time.astimezone(timezone.utc) - timedelta(days=RETENTION_DAYS)
    deleted = 0
    errors: List[str] = []

    for entry in storage.list_entries("visitors"):
        if not isinstance(entry, dict):
            errors.append(f"Unexpected entry in visitors/ listing: {entry!r}")
            continue
        scope = entry.get("name")
        if entry.get("id") is not None:
            errors.append(f"Unexpected object found directly under visitors/: {scope!r}")
            continue
        if not isinstance(scope, str) or not _VISITOR_SCOPE.fullmatch(scope):
            errors.append(f"Invalid visitor scope in Storage listing: {scope!r}")
            continue

        try:
            activity_bytes = storage.download_visitor_object(scope, "visitor.json")
            activity = json.loads(activity_bytes)
            if not isinstance(activity, dict):
                raise ValueError("visitor.json must contain a JSON object")
            last_active_value = activity.get("last_active_at")
            if not isinstance(last_active_value, str):
                raise ValueError("visitor.json is missing last_active_at")
            normalized = (
                last_active_value[:-1] + "+00:00"
                if last_active_value.endswith("Z")
                else last_active_value
            )
            last_active = datetime.fromisoformat(normalized)
            if last_active.tzinfo is None:
                raise ValueError("last_active_at must include a timezone")
            if last_active.astimezone(timezone.utc) > cutoff:
                continue

            storage.delete_visitor(scope)
            if storage.list_visitor_objects(scope):
                raise SupabaseStorageError(
                    f"Visitor data remains after deletion for scope {scope}"
                )
            deleted += 1
        except (
            json.JSONDecodeError,
            ValueError,
            TypeError,
            SupabaseStorageError,
        ) as error:
            errors.append(f"{scope}: {error}")

    return {"deleted": deleted, "errors": errors}


def main() -> int:
    try:
        storage = SupabaseStorage.from_environment()
        result = cleanup_expired_visitors(storage)
    except (ValueError, SupabaseStorageError) as error:
        print(f"Visitor cleanup failed: {error}", file=sys.stderr)
        return 1

    print(f"Expired visitors physically deleted: {result['deleted']}")
    for error in result["errors"]:
        print(f"Cleanup error: {error}", file=sys.stderr)
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
