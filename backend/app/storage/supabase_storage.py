import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional


_SCOPE_PATTERN = re.compile(r"[a-f0-9]{64}\Z")
_BUCKET_PATTERN = re.compile(r"[A-Za-z0-9._-]{1,100}\Z")


class SupabaseStorageError(RuntimeError):
    """Raised when a Supabase Storage operation fails."""


def _validate_scope(scope: str) -> str:
    if not isinstance(scope, str) or not _SCOPE_PATTERN.fullmatch(scope):
        raise ValueError("Invalid visitor storage scope")
    return scope


def _validate_relative_path(path: str) -> str:
    if not isinstance(path, str) or not path or "\\" in path:
        raise ValueError("Invalid object path")
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError("Invalid object path")
    return path


def _quote_path(path: str) -> str:
    return "/".join(urllib.parse.quote(part, safe="") for part in path.split("/"))


class SupabaseStorage:
    """Small server-side client for the private Supabase Storage REST API."""

    def __init__(
        self,
        supabase_url: str,
        service_role_key: str,
        bucket: str = "learnmate-private",
        timeout: int = 30,
    ) -> None:
        parsed_url = urllib.parse.urlparse(supabase_url)
        if parsed_url.scheme not in ("https", "http") or not parsed_url.netloc:
            raise ValueError("SUPABASE_URL must be an absolute HTTP(S) URL")
        if parsed_url.scheme != "https" and parsed_url.hostname not in (
            "localhost",
            "127.0.0.1",
        ):
            raise ValueError("SUPABASE_URL must use HTTPS outside localhost")
        if not service_role_key:
            raise ValueError("SUPABASE_SERVICE_ROLE_KEY is required")
        if not _BUCKET_PATTERN.fullmatch(bucket):
            raise ValueError("Invalid Supabase Storage bucket name")

        self.base_url = supabase_url.rstrip("/") + "/storage/v1"
        self.service_role_key = service_role_key
        self.bucket = bucket
        self.timeout = timeout

    @classmethod
    def from_environment(cls) -> "SupabaseStorage":
        supabase_url = os.getenv("SUPABASE_URL", "")
        service_role_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")
        bucket = os.getenv("SUPABASE_STORAGE_BUCKET") or "learnmate-private"
        return cls(supabase_url, service_role_key, bucket)

    def _request(
        self,
        method: str,
        endpoint: str,
        body: Optional[bytes] = None,
        content_type: Optional[str] = None,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> bytes:
        headers = {
            "apikey": self.service_role_key,
            "Authorization": f"Bearer {self.service_role_key}",
        }
        if content_type:
            headers["Content-Type"] = content_type
        if extra_headers:
            headers.update(extra_headers)
        request = urllib.request.Request(
            self.base_url + endpoint, data=body, headers=headers, method=method
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            detail = error.read(512).decode("utf-8", errors="replace")
            raise SupabaseStorageError(
                f"Supabase Storage {method} failed ({error.code}): {detail}"
            ) from error
        except urllib.error.URLError as error:
            raise SupabaseStorageError(
                f"Supabase Storage {method} request failed: {error.reason}"
            ) from error
        except TimeoutError as error:
            raise SupabaseStorageError(
                f"Supabase Storage {method} request timed out"
            ) from error

    def _visitor_prefix(self, scope: str) -> str:
        return f"visitors/{_validate_scope(scope)}"

    def _object_endpoint(self, object_path: str) -> str:
        return (
            f"/object/{urllib.parse.quote(self.bucket, safe='')}/"
            f"{_quote_path(object_path)}"
        )

    def upload_visitor_object(
        self,
        scope: str,
        relative_path: str,
        data: bytes,
        content_type: str = "application/octet-stream",
        upsert: bool = False,
    ) -> None:
        relative_path = _validate_relative_path(relative_path)
        headers_path = f"{self._visitor_prefix(scope)}/{relative_path}"
        self._request(
            "POST",
            self._object_endpoint(headers_path),
            data,
            content_type,
            {"x-upsert": "true" if upsert else "false"},
        )

    def download_visitor_object(self, scope: str, relative_path: str) -> bytes:
        relative_path = _validate_relative_path(relative_path)
        object_path = f"{self._visitor_prefix(scope)}/{relative_path}"
        return self._request("GET", self._object_endpoint(object_path))

    def touch_visitor(self, scope: str) -> None:
        activity = {
            "last_active_at": datetime.now(timezone.utc).isoformat(),
            "schema_version": 1,
        }
        self.upload_visitor_object(
            scope,
            "visitor.json",
            json.dumps(activity, separators=(",", ":")).encode("utf-8"),
            "application/json",
            upsert=True,
        )

    def list_entries(self, prefix: str = "", limit: int = 100) -> List[Dict[str, Any]]:
        """List direct entries beneath a bucket prefix, paging through all results."""
        if prefix and (prefix.startswith("/") or "\\" in prefix or ".." in prefix.split("/")):
            raise ValueError("Invalid Storage prefix")
        entries: List[Dict[str, Any]] = []
        offset = 0
        bucket = urllib.parse.quote(self.bucket, safe="")
        while True:
            payload = json.dumps(
                {
                    "prefix": prefix.strip("/"),
                    "limit": limit,
                    "offset": offset,
                    "sortBy": {"column": "name", "order": "asc"},
                }
            ).encode("utf-8")
            raw = self._request(
                "POST", f"/object/list/{bucket}", payload, "application/json"
            )
            try:
                page = json.loads(raw)
            except json.JSONDecodeError as error:
                raise SupabaseStorageError(
                    "Supabase Storage returned invalid listing JSON"
                ) from error
            if not isinstance(page, list):
                raise SupabaseStorageError(
                    "Supabase Storage returned an unexpected listing"
                )
            entries.extend(page)
            if len(page) < limit:
                break
            offset += limit
        return entries

    def list_visitor_entries(
        self, scope: str, relative_prefix: str = ""
    ) -> List[Dict[str, Any]]:
        """Recursively list object metadata beneath one verified visitor prefix."""
        root = self._visitor_prefix(scope)
        if relative_prefix:
            relative_prefix = _validate_relative_path(relative_prefix)
            root = f"{root}/{relative_prefix}"
        pending = [root]
        objects: List[Dict[str, Any]] = []
        visited = set()
        while pending:
            prefix = pending.pop()
            if prefix in visited:
                continue
            visited.add(prefix)
            for entry in self.list_entries(prefix):
                name = entry.get("name")
                if not isinstance(name, str) or not name or "/" in name or name in (".", ".."):
                    raise SupabaseStorageError("Invalid object name in Storage listing")
                path = f"{prefix}/{name}"
                if entry.get("id") is not None or entry.get("metadata") is not None:
                    objects.append(
                        {
                            "path": path[len(self._visitor_prefix(scope)) + 1 :],
                            "size": (entry.get("metadata") or {}).get("size", 0),
                        }
                    )
                else:
                    pending.append(path)
        return objects

    def list_visitor_objects(
        self, scope: str, relative_prefix: str = ""
    ) -> List[str]:
        """Recursively list object keys owned by one verified visitor scope."""
        return [
            item["path"]
            for item in self.list_visitor_entries(scope, relative_prefix)
        ]

    def remove_visitor_objects(
        self, scope: str, relative_paths: Iterable[str]
    ) -> None:
        prefix = self._visitor_prefix(scope)
        object_paths = [
            f"{prefix}/{_validate_relative_path(path)}" for path in relative_paths
        ]
        bucket = urllib.parse.quote(self.bucket, safe="")
        for start in range(0, len(object_paths), 100):
            payload = json.dumps(
                {"prefixes": object_paths[start : start + 100]}
            ).encode("utf-8")
            self._request("DELETE", f"/object/{bucket}", payload, "application/json")

    def delete_visitor(self, scope: str) -> None:
        """Delete every object under one verified visitor prefix."""
        self.remove_visitor_objects(scope, self.list_visitor_objects(scope))        

