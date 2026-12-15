"""End-to-end FastAPI endpoint tests using real SQLite + LanceDB and stubbed NLP/OSINT."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

import app.main as main_mod
from app.config import Settings


class StubNLPPipeline:
    def summarize_batch(self, texts: list[str], topic: str | None = None) -> list[str]:
        return [f"Summary ({topic}): {t[:60]}" for t in texts]

    def get_stances_batch(self, texts: list[str], topic: str) -> list[dict]:
        out = []
        for t in texts:
            low = t.lower()
            if "boost" in low or "support" in low:
                out.append({"stance": "positive", "confidence": 0.92})
            elif "crisis" in low or "decline" in low:
                out.append({"stance": "negative", "confidence": 0.88})
            else:
                out.append({"stance": "neutral", "confidence": 0.70})
        return out

    def embed_batch(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        vecs = []
        for t in texts:
            v = np.zeros(384, dtype=np.float32)
            if "water" in t.lower():
                v[0] = 1.0
            else:
                v[1] = 1.0
            vecs.append(v)
        return np.vstack(vecs)

    def get_embedding(self, text: str) -> np.ndarray:
        return self.embed_batch([text])[0]

    def get_status(self) -> dict:
        return {
            "ml_profile": "nano",
            "stance_mode": "biencoder",
            "embedding_model": "stub-minilm",
            "nli_model": "stub-nli",
            "embedder_loaded": True,
            "nli_loaded": False,
            "rss_mb": 42.0,
        }


def test_search_offline_and_stats_flow(tmp_path, monkeypatch):
    cfg = Settings(
        data_dir=tmp_path,
        model_cache_dir=tmp_path / "cache",
        sqlite_path=tmp_path / "tracker.db",
        lancedb_uri=str(tmp_path / "lancedb"),
        ml_profile="nano",
        auth_mode="disabled",
        rate_limit_enabled=False,
    )

    fake_articles = [
        {
            "url": "https://news.example.com/1",
            "title": "Water treaty boosts regional recovery",
            "domain": "news.example.com",
            "full_text": "Water conservation efforts boost supply stability across cities and farms.",
            "published_at": "2026-12-14T15:00:00Z",
        },
        {
            "url": "https://news.example.com/2",
            "title": "Water crisis deepens in southern basins",
            "domain": "news.example.com",
            "full_text": "Water scarcity crisis triggers agricultural decline and rationing.",
            "published_at": "2026-12-14T14:00:00Z",
        },
    ]

    monkeypatch.setattr(main_mod, "search_and_scrape", lambda topic, max_results=15: fake_articles)
    application = main_mod.create_app(cfg)
    application.state.nlp_pipeline = StubNLPPipeline()

    with TestClient(application) as client:
        res = client.post("/api/search", json={"topic": "Water Policy", "action": "new", "max_results": 5})
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "success"
        assert body["processed"] == 2
        assert body["new_clusters"] == 1

        feed = client.get("/api/feed").json()["articles"]
        assert len(feed) == 2
        stances = {a["url"]: a["stance"] for a in feed}
        assert stances["https://news.example.com/1"] == "positive"
        assert stances["https://news.example.com/2"] == "negative"

        stats = client.get("/api/stats").json()
        assert stats["lancedb_count"] == 2
        assert stats["article_count"] == 2

        assert client.post("/api/clear").status_code == 200
        assert client.get("/api/feed").json()["articles"] == []
        assert client.get("/api/lancedb/stats").json()["count"] == 2

        off = client.post("/api/search_offline", json={"topic": "Water", "action": "new", "max_results": 10})
        assert off.status_code == 200
        assert off.json()["processed"] == 2
        assert len(client.get("/api/feed").json()["articles"]) == 2

        assert client.post("/api/lancedb/clear").status_code == 200
        assert client.get("/api/lancedb/stats").json()["count"] == 0
