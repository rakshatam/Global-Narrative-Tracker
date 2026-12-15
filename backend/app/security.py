"""Authentication, scrypt password hashing, HMAC session tokens, rate limiting, and security headers."""

from __future__ import annotations

import base64
import getpass
import hashlib
import hmac
import json
import secrets
import threading
import time
from collections import deque

from fastapi import HTTPException, Request, status

from app.config import Settings

SESSION_COOKIE_NAME = "gnt_session"
MAX_REQUEST_BODY_BYTES = 65_536  # 64 KB cap for JSON API requests


def hash_password(password: str) -> str:
    """Create a salted scrypt password hash formatted as scrypt$salt$digest."""
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=16384,
        r=8,
        p=1,
        dklen=32,
    )
    return f"scrypt${salt.hex()}${digest.hex()}"


def verify_password(password: str, settings: Settings) -> bool:
    """Verify password against AUTH_PASSWORD_HASH (scrypt) or AUTH_PASSWORD in constant time."""
    if settings.auth_password_hash:
        parts = settings.auth_password_hash.split("$")
        if len(parts) != 3 or parts[0] != "scrypt":
            return False
        try:
            salt = bytes.fromhex(parts[1])
            expected = bytes.fromhex(parts[2])
        except ValueError:
            return False
        candidate = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=16384,
            r=8,
            p=1,
            dklen=len(expected),
        )
        return hmac.compare_digest(candidate, expected)

    if settings.auth_password:
        return hmac.compare_digest(
            password.encode("utf-8"),
            settings.auth_password.encode("utf-8"),
        )
    return False


def create_session_token(username: str, settings: Settings) -> str:
    """Issue a compact HMAC-SHA256 signed session token."""
    now = int(time.time())
    payload = {"sub": username, "iat": now, "exp": now + settings.session_ttl_seconds}
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    b64 = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    sig = hmac.new(
        settings.session_secret.encode("utf-8"),
        b64.encode("ascii"),
        hashlib.sha256,
    ).hexdigest()
    return f"{b64}.{sig}"


def verify_session_token(token: str, settings: Settings) -> str | None:
    """Validate token signature and expiration; return username or None."""
    if not token or "." not in token:
        return None
    b64, sig = token.split(".", 1)
    expected_sig = hmac.new(
        settings.session_secret.encode("utf-8"),
        b64.encode("ascii"),
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(sig, expected_sig):
        return None

    try:
        padded = b64 + "=" * (-len(b64) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        sub = payload.get("sub")
        return str(sub) if sub else None
    except Exception:
        return None


def extract_authenticated_actor(request: Request) -> str | None:
    """Authenticate request via X-API-Key, Bearer token, or signed gnt_session cookie."""
    settings: Settings = request.app.state.settings

    x_api_key = (request.headers.get("x-api-key") or "").strip()
    auth_header = (request.headers.get("authorization") or "").strip()
    bearer_val = ""
    if auth_header.lower().startswith("bearer "):
        bearer_val = auth_header[7:].strip()

    if settings.api_key:
        for candidate in (x_api_key, bearer_val):
            if candidate and hmac.compare_digest(candidate, settings.api_key):
                return "api_key"

    cookie_token = request.cookies.get(SESSION_COOKIE_NAME, "").strip()
    for token in (cookie_token, bearer_val):
        username = verify_session_token(token, settings)
        if username:
            return username

    return None


def require_auth(request: Request) -> str:
    """FastAPI dependency enforcing authentication when auth_required is True."""
    settings: Settings = request.app.state.settings
    if not settings.auth_required:
        return "anonymous"

    actor = extract_authenticated_actor(request)
    if not actor:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return actor


def get_client_ip(request: Request, trust_proxy: bool) -> str:
    if trust_proxy:
        xff = request.headers.get("x-forwarded-for", "")
        if xff:
            first_hop = xff.split(",")[0].strip()
            if first_hop:
                return first_hop
    return request.client.host if request.client else "unknown"


class SlidingWindowRateLimiter:
    """Thread-safe in-memory per-IP sliding window rate limiter."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hits: dict[tuple[str, str], deque[float]] = {}

    def check(self, bucket: str, client_ip: str, limit: int, window_seconds: int = 60) -> None:
        now = time.monotonic()
        cutoff = now - window_seconds
        key = (bucket, client_ip)
        with self._lock:
            q = self._hits.setdefault(key, deque())
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= limit:
                retry_after = max(1, int(window_seconds - (now - q[0])))
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail=f"Rate limit exceeded for {bucket}. Retry in {retry_after}s.",
                    headers={"Retry-After": str(retry_after)},
                )
            q.append(now)

    def clear(self) -> None:
        with self._lock:
            self._hits.clear()


def _cli() -> None:
    import sys

    if "--hash-password" in sys.argv:
        pw = getpass.getpass("Enter password to hash (scrypt): ")
        if len(pw) < 8:
            print("Error: password must be at least 8 characters.", file=sys.stderr)
            raise SystemExit(1)
        print(hash_password(pw))


if __name__ == "__main__":
    _cli()
