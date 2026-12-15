"""FastAPI application entrypoint and route definitions for Global Narrative Tracker."""

from __future__ import annotations

import hashlib
import hmac
import logging
import threading
import time
from contextlib import asynccontextmanager
from typing import Any, Literal

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, generate_latest
from pydantic import BaseModel, Field, field_validator

from app import storage
from app.config import Settings, get_settings
from app.narrative_clusterer import NarrativeClusterer
from app.nlp_pipeline import NLPPipeline
from app.osint_fetcher import search_and_scrape
from app.security import (
    MAX_REQUEST_BODY_BYTES,
    SESSION_COOKIE_NAME,
    SlidingWindowRateLimiter,
    create_session_token,
    extract_authenticated_actor,
    get_client_ip,
    require_auth,
    verify_password,
)

logger = logging.getLogger(__name__)

SEARCH_REQUESTS = Counter(
    "gnt_search_requests_total", "Total narrative search requests", ["mode"]
)
ARTICLES_PROCESSED = Counter(
    "gnt_articles_processed_total", "Total articles processed through the pipeline"
)
PROCESS_RSS_BYTES = Gauge(
    "gnt_process_rss_bytes", "Resident Set Size memory of the backend process in bytes"
)


class SearchRequest(BaseModel):
    topic: str = Field(..., min_length=2, max_length=120)
    action: Literal["new", "update"] = "new"
    max_results: int = Field(default=15, ge=1, le=30)

    @field_validator("topic")
    @classmethod
    def _clean_topic(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("topic must contain at least 2 non-whitespace characters")
        return cleaned


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=256)


def _rehydrate_clusterer(app: FastAPI) -> None:
    settings: Settings = app.state.settings
    clusterer: NarrativeClusterer = app.state.clusterer
    lance_table = app.state.lance_table

    doc_clusters = dict(storage.get_all_doc_clusters(settings.sqlite_path))
    if not doc_clusters or lance_table is None:
        return

    try:
        rows = lance_table.to_arrow().to_pylist()
    except Exception:
        return

    items: list[tuple[str, np.ndarray, str]] = []
    for row in rows:
        doc_id = row.get("doc_id")
        cluster_id = doc_clusters.get(doc_id)
        vec = row.get("vector")
        if doc_id and cluster_id and vec is not None:
            items.append((doc_id, np.asarray(vec, dtype=np.float32), cluster_id))

    clusterer.load_existing(items)


def _store_clustered_articles(
    *,
    articles: list[dict[str, Any]],
    embeddings: np.ndarray,
    clusterer: NarrativeClusterer,
    sqlite_path: Any,
    threshold: float,
) -> tuple[int, int]:
    """Shared clustering and SQLite persistence helper used by online and offline search."""
    existing_clusters = clusterer.stats()["cluster_count"]
    seen_doc_ids: set[str] = set()
    db_rows: list[tuple[Any, ...]] = []

    for item, emb in zip(articles, embeddings):
        doc_id = item["doc_id"]
        if doc_id in seen_doc_ids:
            continue
        seen_doc_ids.add(doc_id)

        cluster_id = clusterer.assign_and_insert(
            doc_id=doc_id,
            embedding=emb,
            threshold=threshold,
        )
        db_rows.append(
            (
                doc_id,
                item["url"],
                item["title"],
                item["domain"],
                item["summary"],
                item["stance"],
                float(item["confidence"]),
                cluster_id,
                item.get("published_at"),
            )
        )

    storage.insert_articles_batch(db_rows, db_path=sqlite_path)
    new_clusters = max(0, clusterer.stats()["cluster_count"] - existing_clusters)
    return len(db_rows), new_clusters


def _rate_limit(bucket: str, limit: int):
    def _dep(request: Request) -> None:
        cfg: Settings = request.app.state.settings
        if not cfg.rate_limit_enabled:
            return
        limiter: SlidingWindowRateLimiter = request.app.state.rate_limiter
        ip = get_client_ip(request, cfg.trust_proxy_headers)
        limiter.check(bucket=bucket, client_ip=ip, limit=limit, window_seconds=60)

    return _dep


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    active_settings = custom_settings or get_settings()

    if active_settings.auth_mode == "enforced" and not active_settings.has_any_credentials:
        raise RuntimeError(
            "AUTH_MODE=enforced requires API_KEY or AUTH_PASSWORD/AUTH_PASSWORD_HASH."
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        cfg: Settings = app.state.settings
        cfg.data_dir.mkdir(parents=True, exist_ok=True)
        cfg.model_cache_dir.mkdir(parents=True, exist_ok=True)

        if not cfg.auth_required:
            logger.warning(
                "Authentication is disabled (no API_KEY or AUTH_PASSWORD configured). "
                "Set API_KEY / AUTH_PASSWORD_HASH before public deployment."
            )

        storage.init_db(cfg.sqlite_path)
        lance_db, lance_table = storage.init_lancedb(cfg.lancedb_uri)
        app.state.lance_db = lance_db
        app.state.lance_table = lance_table
        _rehydrate_clusterer(app)

        if cfg.mlflow_enabled:
            try:
                import mlflow

                mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
                mlflow.set_experiment("Global_Narrative_Tracker")
            except Exception as exc:
                logger.warning("MLflow initialization skipped: %s", exc)

        yield

    application = FastAPI(
        title="Global Narrative Tracker API",
        docs_url=None if active_settings.auth_required else "/docs",
        redoc_url=None,
        lifespan=lifespan,
    )
    application.state.settings = active_settings
    application.state.clusterer = NarrativeClusterer(vector_dim=384)
    application.state.nlp_pipeline = NLPPipeline(settings=active_settings)
    application.state.lance_db = None
    application.state.lance_table = None
    application.state.pipeline_lock = threading.RLock()
    application.state.rate_limiter = SlidingWindowRateLimiter()

    application.add_middleware(
        CORSMiddleware,
        allow_origins=active_settings.allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "X-API-Key"],
    )

    @application.middleware("http")
    async def security_headers_and_body_cap(request: Request, call_next):
        content_len = request.headers.get("content-length")
        if content_len and content_len.isdigit() and int(content_len) > MAX_REQUEST_BODY_BYTES:
            return Response(
                content='{"detail":"Request payload exceeds 64 KB limit"}',
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                media_type="application/json",
            )

        response: Response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        if request.url.path.startswith(("/api/", "/metrics")):
            response.headers["Cache-Control"] = "no-store"
        return response

    @application.get("/")
    @application.get("/health")
    @application.get("/api/health")
    def health_check(request: Request) -> dict[str, Any]:
        cfg: Settings = request.app.state.settings
        pipeline: NLPPipeline = request.app.state.nlp_pipeline
        status_info = pipeline.get_status()
        PROCESS_RSS_BYTES.set(status_info["rss_mb"] * 1024 * 1024)
        return {
            "status": "ok",
            "auth_required": cfg.auth_required,
            "lancedb_active": request.app.state.lance_table is not None,
            **status_info,
        }

    @application.get("/api/auth/status")
    def auth_status(request: Request) -> dict[str, Any]:
        cfg: Settings = request.app.state.settings
        actor = extract_authenticated_actor(request) if cfg.auth_required else "local_dev"
        return {
            "auth_required": cfg.auth_required,
            "password_login_enabled": cfg.has_password_auth,
            "authenticated": bool(actor) if cfg.auth_required else True,
            "username": actor,
        }

    @application.post(
        "/api/auth/login",
        dependencies=[Depends(_rate_limit("auth", 10))],
    )
    def login(req: LoginRequest, request: Request, response: Response) -> dict[str, Any]:
        cfg: Settings = request.app.state.settings
        if not cfg.has_password_auth:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Password login is not configured on this server.",
            )

        user_ok = hmac.compare_digest(
            req.username.strip().encode("utf-8"),
            cfg.auth_username.encode("utf-8"),
        )
        pass_ok = verify_password(req.password, cfg)
        if not (user_ok and pass_ok):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid username or password",
            )

        token = create_session_token(cfg.auth_username, cfg)
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=token,
            max_age=cfg.session_ttl_seconds,
            httponly=True,
            samesite="lax",
            secure=cfg.cookie_secure,
            path="/",
        )
        return {"status": "ok", "username": cfg.auth_username}

    @application.post("/api/auth/logout")
    def logout(request: Request, response: Response) -> dict[str, str]:
        cfg: Settings = request.app.state.settings
        response.delete_cookie(
            key=SESSION_COOKIE_NAME,
            path="/",
            samesite="lax",
            secure=cfg.cookie_secure,
        )
        return {"status": "ok"}

    @application.get("/metrics", dependencies=[Depends(require_auth)])
    def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @application.get(
        "/api/stats",
        dependencies=[Depends(require_auth), Depends(_rate_limit("api", 300))],
    )
    def get_system_stats(request: Request) -> dict[str, Any]:
        cfg: Settings = request.app.state.settings
        pipeline: NLPPipeline = request.app.state.nlp_pipeline
        clusterer: NarrativeClusterer = request.app.state.clusterer
        lance_table = request.app.state.lance_table

        lance_count = 0
        if lance_table is not None:
            try:
                lance_count = int(lance_table.count_rows())
            except Exception:
                try:
                    lance_count = len(lance_table)
                except Exception:
                    lance_count = 0

        engine_status = pipeline.get_status()
        PROCESS_RSS_BYTES.set(engine_status["rss_mb"] * 1024 * 1024)
        return {
            **engine_status,
            **storage.get_article_stats(cfg.sqlite_path),
            "auth_required": cfg.auth_required,
            "clustering": clusterer.stats(),
            "lancedb_count": lance_count,
        }

    @application.get(
        "/api/feed",
        dependencies=[Depends(require_auth), Depends(_rate_limit("api", 300))],
    )
    def get_feed(request: Request) -> dict[str, Any]:
        cfg: Settings = request.app.state.settings
        return {"articles": storage.get_latest_articles(limit=50, db_path=cfg.sqlite_path)}

    @application.post(
        "/api/search",
        dependencies=[Depends(require_auth), Depends(_rate_limit("search", 15))],
    )
    def run_search_pipeline(req: SearchRequest, request: Request) -> dict[str, Any]:
        cfg: Settings = request.app.state.settings
        if req.max_results > cfg.max_results_limit:
            raise HTTPException(
                status_code=422,
                detail=f"max_results cannot exceed {cfg.max_results_limit}",
            )

        SEARCH_REQUESTS.labels(mode="live").inc()
        start_time = time.time()
        pipeline: NLPPipeline = request.app.state.nlp_pipeline
        clusterer: NarrativeClusterer = request.app.state.clusterer
        lock: threading.RLock = request.app.state.pipeline_lock

        mlflow_mod = None
        mlflow_active = False
        if cfg.mlflow_enabled:
            try:
                import mlflow as _mlflow

                mlflow_mod = _mlflow
                mlflow_mod.start_run(run_name=f"Search: {req.topic}")
                mlflow_mod.log_param("topic", req.topic)
                mlflow_mod.log_param("action", req.action)
                mlflow_mod.log_param("max_results", req.max_results)
                mlflow_active = True
            except Exception:
                mlflow_active = False

        try:
            scraped_data = search_and_scrape(req.topic, max_results=req.max_results)

            unique_items: list[dict[str, Any]] = []
            seen_ids: set[str] = set()
            for item in scraped_data:
                doc_id = hashlib.md5(item["url"].encode("utf-8"), usedforsecurity=False).hexdigest()
                if doc_id in seen_ids:
                    continue
                seen_ids.add(doc_id)
                unique_items.append({**item, "doc_id": doc_id})

            processed_count = 0
            new_clusters = 0

            if unique_items:
                full_texts = [item["full_text"] for item in unique_items]
                summaries = pipeline.summarize_batch(full_texts, topic=req.topic)
                stances = pipeline.get_stances_batch(summaries, req.topic)
                embeddings = pipeline.embed_batch(full_texts, batch_size=16)

                enriched: list[dict[str, Any]] = []
                lance_rows: list[dict[str, Any]] = []
                for item, summary, stance_res, emb in zip(
                    unique_items, summaries, stances, embeddings
                ):
                    pub_at = item.get("published_at") or storage.utc_now_iso()
                    enriched.append(
                        {
                            "doc_id": item["doc_id"],
                            "url": item["url"],
                            "title": item["title"],
                            "domain": item["domain"],
                            "summary": summary,
                            "stance": stance_res["stance"],
                            "confidence": float(stance_res["confidence"]),
                            "published_at": pub_at,
                        }
                    )
                    lance_rows.append(
                        {
                            "doc_id": item["doc_id"],
                            "url": item["url"],
                            "title": item["title"],
                            "domain": item["domain"],
                            "summary": summary,
                            "stance": stance_res["stance"],
                            "confidence": float(stance_res["confidence"]),
                            "published_at": pub_at,
                            "vector": emb.tolist(),
                        }
                    )

                with lock:
                    if req.action == "new":
                        storage.reset_db(cfg.sqlite_path)
                        clusterer.clear()

                    storage.upsert_lancedb_batch(request.app.state.lance_table, lance_rows)
                    processed_count, new_clusters = _store_clustered_articles(
                        articles=enriched,
                        embeddings=embeddings,
                        clusterer=clusterer,
                        sqlite_path=cfg.sqlite_path,
                        threshold=cfg.cluster_sim_threshold,
                    )
            else:
                with lock:
                    if req.action == "new":
                        storage.reset_db(cfg.sqlite_path)
                        clusterer.clear()

            ARTICLES_PROCESSED.inc(processed_count)
            exec_time = time.time() - start_time
            PROCESS_RSS_BYTES.set(pipeline.get_status()["rss_mb"] * 1024 * 1024)

            if mlflow_active and mlflow_mod is not None:
                try:
                    mlflow_mod.log_metric("processed_articles", processed_count)
                    mlflow_mod.log_metric("new_clusters", new_clusters)
                    mlflow_mod.log_metric("execution_time_seconds", exec_time)
                except Exception as exc:
                    logger.debug("MLflow metric logging failed: %s", exc)

            return {
                "status": "success",
                "processed": processed_count,
                "new_clusters": new_clusters,
                "topic": req.topic,
                "time": round(exec_time, 3),
            }
        finally:
            if mlflow_active and mlflow_mod is not None:
                try:
                    mlflow_mod.end_run()
                except Exception as exc:
                    logger.debug("MLflow end_run failed: %s", exc)

    @application.post(
        "/api/search_offline",
        dependencies=[Depends(require_auth), Depends(_rate_limit("api", 180))],
    )
    def search_offline(req: SearchRequest, request: Request) -> dict[str, Any]:
        cfg: Settings = request.app.state.settings
        lance_table = request.app.state.lance_table
        if lance_table is None:
            raise HTTPException(status_code=500, detail="LanceDB is not active.")
        if req.max_results > cfg.max_results_limit:
            raise HTTPException(
                status_code=422,
                detail=f"max_results cannot exceed {cfg.max_results_limit}",
            )

        SEARCH_REQUESTS.labels(mode="offline").inc()
        start_time = time.time()
        pipeline: NLPPipeline = request.app.state.nlp_pipeline
        clusterer: NarrativeClusterer = request.app.state.clusterer
        lock: threading.RLock = request.app.state.pipeline_lock

        query_emb = pipeline.get_embedding(req.topic)
        q_norm = float(np.linalg.norm(query_emb))

        try:
            results = (
                lance_table.search(query_emb.tolist())
                .limit(req.max_results)
                .to_arrow()
                .to_pylist()
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"LanceDB search failed: {exc}") from exc

        matched_articles: list[dict[str, Any]] = []
        matched_vectors: list[np.ndarray] = []

        for row in results:
            emb = np.asarray(row["vector"], dtype=np.float32)
            emb_norm = float(np.linalg.norm(emb))
            if q_norm < 1e-12 or emb_norm < 1e-12:
                continue
            query_sim = float(np.dot(query_emb, emb) / (q_norm * emb_norm))
            if query_sim < cfg.offline_min_similarity:
                continue
            matched_articles.append(
                {
                    "doc_id": row["doc_id"],
                    "url": row["url"],
                    "title": row["title"],
                    "domain": row["domain"],
                    "summary": row["summary"],
                    "stance": row["stance"],
                    "confidence": float(row["confidence"]),
                    "published_at": row.get("published_at") or storage.utc_now_iso(),
                }
            )
            matched_vectors.append(emb)

        with lock:
            if req.action == "new":
                storage.reset_db(cfg.sqlite_path)
                clusterer.clear()
            if matched_articles:
                vec_mat = np.vstack(matched_vectors)
                processed_count, new_clusters = _store_clustered_articles(
                    articles=matched_articles,
                    embeddings=vec_mat,
                    clusterer=clusterer,
                    sqlite_path=cfg.sqlite_path,
                    threshold=cfg.cluster_sim_threshold,
                )
            else:
                processed_count, new_clusters = 0, 0

        exec_time = time.time() - start_time
        return {
            "status": "success",
            "processed": processed_count,
            "new_clusters": new_clusters,
            "topic": req.topic,
            "time": round(exec_time, 3),
        }

    @application.post(
        "/cluster/query",
        dependencies=[Depends(require_auth), Depends(_rate_limit("api", 180))],
    )
    def query_cluster(req: SearchRequest, request: Request) -> dict[str, Any]:
        pipeline: NLPPipeline = request.app.state.nlp_pipeline
        clusterer: NarrativeClusterer = request.app.state.clusterer
        embedding = pipeline.get_embedding(req.topic)
        candidates = clusterer.query(embedding)
        return {"candidates": candidates}

    @application.post(
        "/api/clear",
        dependencies=[Depends(require_auth), Depends(_rate_limit("api", 60))],
    )
    def clear_database(request: Request) -> dict[str, Any]:
        cfg: Settings = request.app.state.settings
        with request.app.state.pipeline_lock:
            storage.reset_db(cfg.sqlite_path)
            request.app.state.clusterer.clear()
        return {"status": "success", "message": "Database and cluster cache cleared."}

    @application.get(
        "/api/lancedb/stats",
        dependencies=[Depends(require_auth), Depends(_rate_limit("api", 300))],
    )
    def get_lancedb_stats(request: Request) -> dict[str, int]:
        lance_table = request.app.state.lance_table
        count = 0
        if lance_table is not None:
            try:
                count = int(lance_table.count_rows())
            except Exception:
                try:
                    count = len(lance_table)
                except Exception:
                    count = 0
        return {"count": count}

    @application.post(
        "/api/lancedb/clear",
        dependencies=[Depends(require_auth), Depends(_rate_limit("api", 30))],
    )
    def clear_lancedb(request: Request) -> dict[str, str]:
        with request.app.state.pipeline_lock:
            lance_db = request.app.state.lance_db
            if lance_db is not None:
                try:
                    lance_db.drop_table("articles")
                except Exception as exc:
                    logger.debug("Drop LanceDB table skipped: %s", exc)
                request.app.state.lance_table = lance_db.create_table(
                    "articles", schema=storage.LANCE_SCHEMA
                )
        return {"status": "success", "message": "LanceDB cleared."}

    return application


app = create_app()
