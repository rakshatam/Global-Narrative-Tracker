"""Real ONNX inference & low-RAM budget smoke test (opt-in via RUN_ML_SMOKE=1)."""

from __future__ import annotations

import gc
import os
from pathlib import Path

import numpy as np
import psutil
import pytest

from app.config import Settings
from app.nlp_pipeline import NLPPipeline


@pytest.mark.skipif(
    os.getenv("RUN_ML_SMOKE") != "1",
    reason="Set RUN_ML_SMOKE=1 to run ONNX model download/inference test",
)
def test_real_onnx_models_and_ram_budget(tmp_path):
    cache_dir = Path(os.getenv("MODEL_CACHE_DIR") or (tmp_path / "ml_cache"))

    article = (
        "Global solar energy capacity surged by 35 percent this year as battery storage costs plunged. "
        "Grid operators reported stronger reliability and lower wholesale electricity prices across regions. "
        "Analysts expect continued clean power investment through the decade despite minor permitting delays."
    )

    nano_engine = NLPPipeline(
        settings=Settings(
            data_dir=tmp_path,
            model_cache_dir=cache_dir,
            ml_profile="nano",
            ort_threads=1,
        )
    )
    emb = nano_engine.get_embedding(article)
    assert emb.shape == (384,)
    assert np.isclose(np.linalg.norm(emb), 1.0, atol=1e-3)

    summary = nano_engine.summarize_text(article, topic="Solar Energy")
    assert len(summary) > 30

    nano_pos = nano_engine.get_stance(
        "The new clean energy bill is a major breakthrough boosting jobs and lowering costs.",
        "Clean Energy Bill",
    )
    assert nano_pos["stance"] == "positive"

    nano_rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    print(f"\n[ML Smoke] Nano profile RSS: {nano_rss_mb:.1f} MB")
    assert nano_rss_mb < 320.0, f"Nano RSS {nano_rss_mb:.1f} MB exceeded 320 MB low-RAM budget"

    # Release nano session before loading balanced profile
    del nano_engine
    gc.collect()

    balanced_engine = NLPPipeline(
        settings=Settings(
            data_dir=tmp_path,
            model_cache_dir=cache_dir,
            ml_profile=os.getenv("ML_PROFILE", "balanced"),
            ort_threads=1,
        )
    )
    pos = balanced_engine.get_stance(
        "The new clean energy bill received enthusiastic praise for slashing emissions and boosting jobs.",
        "Clean Energy Bill",
    )
    neg = balanced_engine.get_stance(
        "Critics strongly condemned the clean energy bill for raising taxes and harming grid reliability.",
        "Clean Energy Bill",
    )
    assert pos["stance"] == "positive"
    assert neg["stance"] == "negative"

    balanced_rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    print(f"[ML Smoke] Balanced profile RSS: {balanced_rss_mb:.1f} MB")
    assert balanced_rss_mb < 550.0, (
        f"Balanced RSS {balanced_rss_mb:.1f} MB exceeded 550 MB budget"
    )
