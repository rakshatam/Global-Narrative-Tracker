"""Security regression tests: SSRF, scrypt/session auth, fail-closed mode, rate limits, and headers."""

from __future__ import annotations

import socket

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.osint_fetcher import extract_article_text, validate_public_url
from app.security import create_session_token, hash_password, verify_session_token


@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/passwd",
        "javascript:alert(1)",
        "http://127.0.0.1/admin",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5:8080/internal",
        "http://192.168.1.1/",
        "http://[::1]/",
        "http://localhost:8000/api/clear",
        "https://user:pass@example.com/",
        "http://example.com:6379/",
    ],
)
def test_ssrf_blocks_unsafe_urls_and_ports(bad_url):
    with pytest.raises(ValueError):
        validate_public_url(bad_url, resolve_dns=False)


def test_ssrf_blocks_dns_resolving_to_private_ip(monkeypatch):
    def fake_getaddrinfo(*_args, **_kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.20.30.40", 80))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    with pytest.raises(ValueError, match="forbidden IP"):
        validate_public_url("https://rebind.attacker.example/news", resolve_dns=True)


def test_ssrf_allows_public_ip(monkeypatch):
    def fake_getaddrinfo(*_args, **_kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    assert validate_public_url("https://example.com/news", resolve_dns=True) == "https://example.com/news"


def test_extract_article_text_strips_scripts():
    html = "<html><body><script>alert(1)</script><p>First paragraph of news article.</p><p>Second paragraph.</p></body></html>"
    text = extract_article_text(html)
    assert "alert(1)" not in text
    assert "First paragraph" in text


def test_enforced_auth_fails_closed_without_credentials(tmp_path):
    cfg = Settings(
        data_dir=tmp_path,
        model_cache_dir=tmp_path / "cache",
        sqlite_path=tmp_path / "tracker.db",
        lancedb_uri=str(tmp_path / "lancedb"),
        auth_mode="enforced",
    )
    with pytest.raises(RuntimeError, match="AUTH_MODE=enforced"):
        create_app(cfg)


def test_full_auth_lockdown_scrypt_session_headers_and_body_cap(tmp_path):
    pw_hash = hash_password("correct-horse-battery-staple")
    cfg = Settings(
        data_dir=tmp_path,
        model_cache_dir=tmp_path / "cache",
        sqlite_path=tmp_path / "tracker.db",
        lancedb_uri=str(tmp_path / "lancedb"),
        auth_mode="enforced",
        auth_username="analyst",
        auth_password_hash=pw_hash,
        api_key="super-secret-api-key",
        session_secret="0123456789abcdef" * 4,
        allowed_origins=["https://myapp.vercel.app"],
    )
    application = create_app(cfg)

    # Tampered token must fail verification
    valid_tok = create_session_token("analyst", cfg)
    assert verify_session_token(valid_tok, cfg) == "analyst"
    assert verify_session_token(valid_tok[:-2] + "00", cfg) is None

    with TestClient(application) as client:
        # Public liveness and auth status are accessible and return security headers
        health = client.get("/health")
        assert health.status_code == 200
        assert health.headers["X-Content-Type-Options"] == "nosniff"
        assert health.headers["X-Frame-Options"] == "DENY"

        # All data/control/metrics endpoints reject unauthenticated requests
        for method, path in (
            ("GET", "/api/feed"),
            ("GET", "/api/stats"),
            ("GET", "/api/lancedb/stats"),
            ("GET", "/metrics"),
            ("POST", "/api/clear"),
            ("POST", "/api/lancedb/clear"),
            ("POST", "/api/search"),
        ):
            r = client.request(method, path)
            assert r.status_code == 401, f"{method} {path} should require auth"

        # API key auth works & validates bounds
        assert (
            client.post("/api/clear", headers={"X-API-Key": "super-secret-api-key"}).status_code
            == 200
        )
        assert (
            client.post(
                "/api/search",
                headers={"Authorization": "Bearer super-secret-api-key"},
                json={"topic": "AI", "max_results": 5000, "action": "new"},
            ).status_code
            == 422
        )

        # Oversized body (> 64 KB) rejected with 413
        huge_body = '{"topic": "' + ("a" * 70_000) + '"}'
        r_huge = client.post(
            "/api/search",
            headers={"X-API-Key": "super-secret-api-key", "Content-Type": "application/json"},
            content=huge_body,
        )
        assert r_huge.status_code == 413

        # Wrong password rejected; right password sets HttpOnly gnt_session cookie
        bad_login = client.post(
            "/api/auth/login", json={"username": "analyst", "password": "wrong"}
        )
        assert bad_login.status_code == 401

        good_login = client.post(
            "/api/auth/login",
            json={"username": "analyst", "password": "correct-horse-battery-staple"},
        )
        assert good_login.status_code == 200
        assert client.get("/api/feed").status_code == 200
        assert client.get("/api/auth/status").json()["authenticated"] is True

        # Logout revokes session cookie
        assert client.post("/api/auth/logout").status_code == 200
        assert client.get("/api/feed").status_code == 401


def test_login_rate_limiting(tmp_path):
    cfg = Settings(
        data_dir=tmp_path,
        model_cache_dir=tmp_path / "cache",
        sqlite_path=tmp_path / "tracker.db",
        lancedb_uri=str(tmp_path / "lancedb"),
        auth_mode="enforced",
        auth_username="admin",
        auth_password="strong-password-123",
        rate_limit_enabled=True,
    )
    application = create_app(cfg)
    with TestClient(application) as client:
        for _ in range(10):
            res = client.post("/api/auth/login", json={"username": "admin", "password": "bad"})
            assert res.status_code == 401
        blocked = client.post("/api/auth/login", json={"username": "admin", "password": "bad"})
        assert blocked.status_code == 429
        assert "Retry-After" in blocked.headers
