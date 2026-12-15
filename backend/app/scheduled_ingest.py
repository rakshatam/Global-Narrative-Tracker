"""Scheduled CLI batch ingestion runner targeting the FastAPI search endpoint."""

from __future__ import annotations

import os

import httpx

from app import storage
from app.config import get_settings

DEFAULT_TOPICS = ["Global Economy", "Climate Energy Policy", "AI Regulation"]


def run_ingestion(
    api_base: str | None = None,
    topics: list[str] | None = None,
    max_results: int = 10,
) -> None:
    settings = get_settings()
    base_url = (api_base or os.getenv("BACKEND_URL", "http://127.0.0.1:8000")).rstrip("/")
    headers: dict[str, str] = {}
    if settings.api_key:
        headers["X-API-Key"] = settings.api_key

    for idx, topic in enumerate(topics or DEFAULT_TOPICS):
        action = "new" if idx == 0 else "update"
        print(f"[Ingestion] Running search for '{topic}' (action={action})...")
        try:
            resp = httpx.post(
                f"{base_url}/api/search",
                json={"topic": topic, "action": action, "max_results": max_results},
                headers=headers,
                timeout=120.0,
            )
            resp.raise_for_status()
            print(f" -> Result: {resp.json()}")
        except Exception as exc:
            print(f" -> Failed for {topic}: {exc}")

    deleted = storage.prune_old_articles(hours_to_keep=72, db_path=settings.sqlite_path)
    if deleted > 0:
        print(f"[Maintenance] Pruned {deleted} old articles from SQLite.")


if __name__ == "__main__":
    run_ingestion()
