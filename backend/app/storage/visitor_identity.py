import base64
import hashlib
import hmac
import json
import secrets
import time
from dataclasses import dataclass
from typing import Optional


TOKEN_TTL_SECONDS = 30 * 24 * 60 * 60
TOKEN_VERSION = 1


class InvalidVisitorToken(ValueError):
    """Raised when a visitor capability token is invalid or expired."""


@dataclass(frozen=True)
class VisitorIdentity:
    token: str
    scope: str
    visitor_id: str
    issued_at: int
    expires_at: int


def _secret_bytes(secret: str) -> bytes:
    if not isinstance(secret, str) or len(secret.encode("utf-8")) < 32:
        raise ValueError("VISITOR_TOKEN_SECRET must contain at least 32 bytes")
    return secret.encode("utf-8")


def _encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


def _decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def _issue_token(visitor_id: str, secret: str, now: int) -> str:
    claims = {
        "v": TOKEN_VERSION,
        "sid": visitor_id,
        "iat": now,
        "exp": now + TOKEN_TTL_SECONDS,
    }
    encoded_claims = _encode(
        json.dumps(claims, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    signature = hmac.new(
        _secret_bytes(secret), encoded_claims.encode("ascii"), hashlib.sha256
    ).digest()
    return f"{encoded_claims}.{_encode(signature)}"


def create_visitor_token(secret: str, now: Optional[int] = None) -> str:
    """Create a signed, random bearer token for a new browser visitor."""
    issued_at = int(time.time() if now is None else now)
    visitor_id = _encode(secrets.token_bytes(32))
    return _issue_token(visitor_id, secret, issued_at)


def verify_visitor_token(
    token: str, secret: str, now: Optional[int] = None
) -> VisitorIdentity:
    """Verify a signed token and derive its opaque storage scope."""
    if not isinstance(token, str) or len(token) > 2048:
        raise InvalidVisitorToken("Invalid visitor token")

    try:
        encoded_claims, encoded_signature = token.split(".", 1)
        provided_signature = _decode(encoded_signature)
        expected_signature = hmac.new(
            _secret_bytes(secret), encoded_claims.encode("ascii"), hashlib.sha256
        ).digest()
        if not hmac.compare_digest(provided_signature, expected_signature):
            raise InvalidVisitorToken("Invalid visitor token signature")

        claims = json.loads(_decode(encoded_claims))
        visitor_id = claims["sid"]
        issued_at = int(claims["iat"])
        expires_at = int(claims["exp"])
        current_time = int(time.time() if now is None else now)
    except InvalidVisitorToken:
        raise
    except (ValueError, TypeError, KeyError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise InvalidVisitorToken("Malformed visitor token") from error

    if claims.get("v") != TOKEN_VERSION or not isinstance(visitor_id, str):
        raise InvalidVisitorToken("Unsupported visitor token")
    if issued_at > current_time + 300 or expires_at <= current_time:
        raise InvalidVisitorToken("Visitor token has expired or is not yet valid")
    if expires_at <= issued_at or expires_at - issued_at > TOKEN_TTL_SECONDS:
        raise InvalidVisitorToken("Invalid visitor token lifetime")

    scope = hashlib.sha256(visitor_id.encode("ascii")).hexdigest()
    return VisitorIdentity(
        token=token,
        scope=scope,
        visitor_id=visitor_id,
        issued_at=issued_at,
        expires_at=expires_at,
    )


def refresh_visitor_token(
    identity: VisitorIdentity, secret: str, now: Optional[int] = None
) -> str:
    """Extend a verified visitor's browser token without changing its storage scope."""
    issued_at = int(time.time() if now is None else now)
    return _issue_token(identity.visitor_id, secret, issued_at)
