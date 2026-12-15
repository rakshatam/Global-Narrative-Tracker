"""Centralized runtime configuration loaded from environment variables."""

from __future__ import annotations

import os
import secrets
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseModel):
    data_dir: Path = Field(default_factory=lambda: BACKEND_DIR / "data")
    model_cache_dir: Path = Field(default_factory=lambda: BACKEND_DIR / "ml_cache")
    sqlite_path: Path = Field(default_factory=lambda: BACKEND_DIR / "data" / "tracker.db")
    lancedb_uri: str = ""

    ml_profile: Literal["nano", "balanced"] = "balanced"
    stance_mode: Literal["auto", "onnx_nli", "biencoder", "hf_api"] = "auto"
    ort_threads: int = 1

    embedding_model_id: str = "sentence-transformers/all-MiniLM-L6-v2"
    nli_model_id: str = "Xenova/nli-deberta-v3-xsmall"
    hf_token: str = ""

    # Authentication & security
    auth_mode: Literal["auto", "enforced", "disabled"] = "auto"
    api_key: str = ""
    auth_username: str = "admin"
    auth_password: str = ""
    auth_password_hash: str = ""
    session_secret: str = Field(default_factory=lambda: secrets.token_hex(32))
    session_ttl_seconds: int = 43200  # 12 hours
    cookie_secure: bool = False
    trust_proxy_headers: bool = False
    rate_limit_enabled: bool = True

    allowed_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"]
    )

    mlflow_enabled: bool = False
    mlflow_tracking_uri: str = "http://127.0.0.1:5000"

    max_results_limit: int = 30
    cluster_sim_threshold: float = 0.60
    offline_min_similarity: float = 0.35

    @property
    def resolved_stance_mode(self) -> Literal["onnx_nli", "biencoder", "hf_api"]:
        if self.stance_mode == "auto":
            return "biencoder" if self.ml_profile == "nano" else "onnx_nli"
        return self.stance_mode

    @property
    def has_password_auth(self) -> bool:
        return bool(self.auth_password_hash or self.auth_password)

    @property
    def has_any_credentials(self) -> bool:
        return bool(self.api_key or self.has_password_auth)

    @property
    def auth_required(self) -> bool:
        if self.auth_mode == "disabled":
            return False
        if self.auth_mode == "enforced":
            return True
        return self.has_any_credentials


def _parse_bool(val: str | None, default: bool = False) -> bool:
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _parse_origins(raw: str | None) -> list[str]:
    if not raw:
        return ["http://localhost:3000", "http://127.0.0.1:3000"]
    origins = [o.strip() for o in raw.split(",") if o.strip() and o.strip() != "*"]
    return origins or ["http://localhost:3000", "http://127.0.0.1:3000"]


def get_settings() -> Settings:
    """Build settings dynamically from environment variables."""
    data_dir = Path(os.getenv("DATA_DIR") or (BACKEND_DIR / "data")).resolve()
    model_cache_dir = Path(os.getenv("MODEL_CACHE_DIR") or (BACKEND_DIR / "ml_cache")).resolve()
    sqlite_path = Path(os.getenv("SQLITE_PATH") or (data_dir / "tracker.db")).resolve()
    lancedb_uri = os.getenv("LANCEDB_URI") or str((data_dir / "lancedb").resolve())

    raw_profile = os.getenv("ML_PROFILE", "balanced").strip().lower()
    ml_profile: Literal["nano", "balanced"] = "nano" if raw_profile == "nano" else "balanced"

    raw_stance = os.getenv("STANCE_MODE", "auto").strip().lower()
    stance_mode: Literal["auto", "onnx_nli", "biencoder", "hf_api"] = (
        raw_stance if raw_stance in {"auto", "onnx_nli", "biencoder", "hf_api"} else "auto"
    )

    raw_auth = os.getenv("AUTH_MODE", "auto").strip().lower()
    auth_mode: Literal["auto", "enforced", "disabled"] = (
        raw_auth if raw_auth in {"auto", "enforced", "disabled"} else "auto"
    )

    try:
        ort_threads = max(1, int(os.getenv("ORT_THREADS", "1")))
    except ValueError:
        ort_threads = 1

    try:
        max_results_limit = max(1, min(100, int(os.getenv("MAX_RESULTS_LIMIT", "30"))))
    except ValueError:
        max_results_limit = 30

    try:
        session_ttl = max(300, int(os.getenv("SESSION_TTL_SECONDS", "43200")))
    except ValueError:
        session_ttl = 43200

    session_secret = os.getenv("SESSION_SECRET", "").strip() or secrets.token_hex(32)

    return Settings(
        data_dir=data_dir,
        model_cache_dir=model_cache_dir,
        sqlite_path=sqlite_path,
        lancedb_uri=lancedb_uri,
        ml_profile=ml_profile,
        stance_mode=stance_mode,
        ort_threads=ort_threads,
        embedding_model_id=os.getenv(
            "EMBEDDING_MODEL_ID", "sentence-transformers/all-MiniLM-L6-v2"
        ).strip(),
        nli_model_id=os.getenv("NLI_MODEL_ID", "Xenova/nli-deberta-v3-xsmall").strip(),
        hf_token=os.getenv("HF_TOKEN", "").strip(),
        auth_mode=auth_mode,
        api_key=os.getenv("API_KEY", "").strip(),
        auth_username=os.getenv("AUTH_USERNAME", "admin").strip() or "admin",
        auth_password=os.getenv("AUTH_PASSWORD", "").strip(),
        auth_password_hash=os.getenv("AUTH_PASSWORD_HASH", "").strip(),
        session_secret=session_secret,
        session_ttl_seconds=session_ttl,
        cookie_secure=_parse_bool(os.getenv("COOKIE_SECURE"), default=False),
        trust_proxy_headers=_parse_bool(os.getenv("TRUST_PROXY_HEADERS"), default=False),
        rate_limit_enabled=_parse_bool(os.getenv("RATE_LIMIT_ENABLED"), default=True),
        allowed_origins=_parse_origins(os.getenv("ALLOWED_ORIGINS")),
        mlflow_enabled=_parse_bool(os.getenv("MLFLOW_ENABLED"), default=False),
        mlflow_tracking_uri=os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000").strip(),
        max_results_limit=max_results_limit,
        cluster_sim_threshold=float(os.getenv("CLUSTER_SIM_THRESHOLD", "0.60")),
        offline_min_similarity=float(os.getenv("OFFLINE_MIN_SIMILARITY", "0.35")),
    )
