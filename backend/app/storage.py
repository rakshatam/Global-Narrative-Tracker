"""SQLite (WAL) and LanceDB vector storage helpers."""

from __future__ import annotations

import datetime
import logging
import sqlite3
from pathlib import Path
from typing import Any

import lancedb
import pyarrow as pa

from app.config import get_settings

logger = logging.getLogger(__name__)

LANCE_SCHEMA = pa.schema(
    [
        pa.field("doc_id", pa.string()),
        pa.field("url", pa.string()),
        pa.field("title", pa.string()),
        pa.field("domain", pa.string()),
        pa.field("summary", pa.string()),
        pa.field("stance", pa.string()),
        pa.field("confidence", pa.float32()),
        pa.field("published_at", pa.string()),
        pa.field("vector", pa.list_(pa.float32(), 384)),
    ]
)


def _resolve_db_path(db_path: Path | str | None = None) -> Path:
    path = Path(db_path) if db_path is not None else get_settings().sqlite_path
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def get_connection(db_path: Path | str | None = None) -> sqlite3.Connection:
    path = _resolve_db_path(db_path)
    conn = sqlite3.connect(str(path), timeout=5.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    return conn


def init_db(db_path: Path | str | None = None) -> None:
    """Create the articles table and indexes if missing, migrating columns safely."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS articles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id TEXT UNIQUE,
                url TEXT,
                title TEXT,
                domain TEXT,
                summary TEXT,
                stance TEXT,
                confidence REAL,
                cluster_id TEXT,
                published_at TEXT,
                timestamp TEXT
            )
            """
        )
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(articles)").fetchall()}
        if "published_at" not in cols:
            conn.execute("ALTER TABLE articles ADD COLUMN published_at TEXT")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_timestamp ON articles(timestamp)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_published_at ON articles(published_at)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_cluster ON articles(cluster_id)")
        conn.commit()


def reset_db(db_path: Path | str | None = None) -> None:
    """Delete all articles in the live feed table without dropping schema."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM articles")
        conn.commit()


def get_latest_articles(limit: int = 50, db_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Fetch the newest articles ordered by publication date descending."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT doc_id, url, title, domain, summary, stance, confidence, cluster_id,
                   COALESCE(published_at, timestamp) AS published_at, timestamp
            FROM articles
            ORDER BY COALESCE(published_at, timestamp) DESC, id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def insert_article(
    doc_id: str,
    url: str,
    title: str,
    domain: str,
    summary: str,
    stance: str,
    confidence: float,
    cluster_id: str,
    published_at: str | None = None,
    db_path: Path | str | None = None,
) -> bool:
    """Insert or ignore a processed article into SQLite. Returns True if inserted."""
    ts = utc_now_iso()
    pub = published_at or ts
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO articles
                (doc_id, url, title, domain, summary, stance, confidence, cluster_id, published_at, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (doc_id, url, title, domain, summary, stance, float(confidence), cluster_id, pub, ts),
        )
        conn.commit()
        return cur.rowcount > 0


def insert_articles_batch(
    rows: list[tuple[Any, ...]],
    db_path: Path | str | None = None,
) -> int:
    """Insert a batch of article tuples (8-tuple or 9-tuple with published_at)."""
    if not rows:
        return 0
    ts = utc_now_iso()
    payload = []
    for row in rows:
        if len(row) == 8:
            payload.append((*row, ts, ts))
        else:
            doc_id, url, title, domain, summary, stance, conf, cid, pub = row[:9]
            payload.append((doc_id, url, title, domain, summary, stance, conf, cid, pub or ts, ts))
    with get_connection(db_path) as conn:
        cur = conn.executemany(
            """
            INSERT OR IGNORE INTO articles
                (doc_id, url, title, domain, summary, stance, confidence, cluster_id, published_at, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            payload,
        )
        conn.commit()
        return max(0, cur.rowcount)


def get_cluster_id(doc_id: str, db_path: Path | str | None = None) -> str | None:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT cluster_id FROM articles WHERE doc_id = ?", (doc_id,)
        ).fetchone()
    return row["cluster_id"] if row else None


def get_all_doc_clusters(db_path: Path | str | None = None) -> list[tuple[str, str]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT doc_id, cluster_id FROM articles WHERE doc_id IS NOT NULL AND cluster_id IS NOT NULL"
        ).fetchall()
    return [(row["doc_id"], row["cluster_id"]) for row in rows]


def get_article_stats(db_path: Path | str | None = None) -> dict[str, int]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS total, COUNT(DISTINCT cluster_id) AS clusters FROM articles"
        ).fetchone()
    return {
        "article_count": int(row["total"]) if row else 0,
        "cluster_count": int(row["clusters"]) if row else 0,
    }


def prune_old_articles(hours_to_keep: int = 72, db_path: Path | str | None = None) -> int:
    """Delete articles older than hours_to_keep UTC hours."""
    cutoff = (
        datetime.datetime.now(datetime.timezone.utc)
        - datetime.timedelta(hours=hours_to_keep)
    ).strftime("%Y-%m-%dT%H:%M:%SZ")
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM articles WHERE timestamp < ?", (cutoff,))
        deleted_count = cur.rowcount
        conn.commit()
        if deleted_count > 50:
            conn.execute("VACUUM")
    return max(0, deleted_count)


def init_lancedb(uri: str) -> tuple[Any | None, Any | None]:
    """Connect to LanceDB and create or migrate the articles vector table."""
    try:
        lance_db = lancedb.connect(uri)
        try:
            table = lance_db.open_table("articles")
            if "domain" not in table.schema.names or "published_at" not in table.schema.names:
                lance_db.drop_table("articles")
                table = lance_db.create_table("articles", schema=LANCE_SCHEMA)
        except Exception:
            table = lance_db.create_table("articles", schema=LANCE_SCHEMA)
        return lance_db, table
    except Exception as exc:
        logger.warning("Failed to initialize LanceDB at %s: %s", uri, exc)
        return None, None


def upsert_lancedb_batch(table: Any, rows: list[dict[str, Any]]) -> None:
    if table is None or not rows:
        return
    try:
        (
            table.merge_insert("doc_id")
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute(rows)
        )
    except Exception as exc:
        logger.debug("LanceDB merge_insert fallback to add: %s", exc)
        table.add(rows)
