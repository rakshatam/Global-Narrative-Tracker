"""Tests for SQLite persistence, deduplication, and pruning."""

from __future__ import annotations

import datetime
import sqlite3

from app import storage


def test_init_db_preserves_existing_articles(tmp_path):
    db_path = tmp_path / "tracker.db"
    storage.init_db(db_path)
    inserted = storage.insert_article(
        doc_id="doc1",
        url="https://example.com/a",
        title="Article One",
        domain="example.com",
        summary="Summary text",
        stance="positive",
        confidence=0.91,
        cluster_id="c1",
        published_at="2026-12-14T15:00:00Z",
        db_path=db_path,
    )
    assert inserted is True

    storage.init_db(db_path)
    rows = storage.get_latest_articles(db_path=db_path)
    assert len(rows) == 1
    assert rows[0]["doc_id"] == "doc1"
    assert rows[0]["published_at"] == "2026-12-14T15:00:00Z"


def test_duplicate_doc_id_ignored_and_batch_stats(tmp_path):
    db_path = tmp_path / "tracker.db"
    storage.init_db(db_path)
    storage.insert_articles_batch(
        [
            ("d1", "https://a.com/1", "T1", "a.com", "S1", "neutral", 0.5, "c1"),
            ("d2", "https://b.com/2", "T2", "b.com", "S2", "negative", 0.8, "c2"),
            ("d1", "https://a.com/1", "T1", "a.com", "S1", "neutral", 0.5, "c1"),
        ],
        db_path=db_path,
    )
    stats = storage.get_article_stats(db_path)
    assert stats["article_count"] == 2
    assert stats["cluster_count"] == 2
    assert storage.get_cluster_id("d2", db_path=db_path) == "c2"


def test_prune_old_articles(tmp_path):
    db_path = tmp_path / "tracker.db"
    storage.init_db(db_path)
    old_ts = (
        datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=100)
    ).strftime("%Y-%m-%dT%H:%M:%SZ")
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "INSERT INTO articles (doc_id, url, title, domain, summary, stance, confidence, cluster_id, published_at, timestamp) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("old1", "https://old.com", "Old", "old.com", "Old summary", "neutral", 0.5, "c0", old_ts, old_ts),
        )
        conn.commit()

    storage.insert_article(
        "new1", "https://new.com", "New", "new.com", "New summary", "positive", 0.9, "c1", db_path=db_path
    )

    deleted = storage.prune_old_articles(hours_to_keep=72, db_path=db_path)
    assert deleted == 1
    remaining = storage.get_latest_articles(db_path=db_path)
    assert [r["doc_id"] for r in remaining] == ["new1"]
