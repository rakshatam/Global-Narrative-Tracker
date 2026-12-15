"""Real ONNX inference & low-RAM budget smoke test (opt-in via RUN_ML_SMOKE=1)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from app.config import Settings
from app.nlp_pipeline import NLPPipeline

BACKEND_DIR = Path(__file__).resolve().parent.parent


def _measure_clean_profile_rss(profile: str, cache_dir: Path) -> float:
    """Measure RSS inside a clean Python worker (excluding pytest framework overhead)."""
    script = (
        "import os, psutil; "
        "from pathlib import Path; "
        "from app.config import Settings; "
        "from app.nlp_pipeline import NLPPipeline; "
        "eng = NLPPipeline(Settings(model_cache_dir=Path(os.environ['MODEL_CACHE_DIR']), ml_profile=os.environ['TARGET_PROFILE'], ort_threads=1)); "
        "_ = eng.get_embedding('Solar power grew rapidly across regions this year.'); "
        "_ = eng.get_stance('Solar power grew rapidly across regions this year.', 'Solar Energy'); "
        "print(round(psutil.Process(os.getpid()).memory_info().rss / 1048576, 1))"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(BACKEND_DIR)
    env["MODEL_CACHE_DIR"] = str(cache_dir)
    env["TARGET_PROFILE"] = profile
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script],
        cwd=str(BACKEND_DIR),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return float(proc.stdout.strip().splitlines()[-1])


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

    nano_rss_mb = _measure_clean_profile_rss("nano", cache_dir)
    balanced_rss_mb = _measure_clean_profile_rss("balanced", cache_dir)
    print(f"\n[ML Smoke] Clean worker RSS -> nano: {nano_rss_mb:.1f} MB | balanced: {balanced_rss_mb:.1f} MB")

    assert nano_rss_mb < 300.0, f"Nano worker RSS {nano_rss_mb:.1f} MB exceeded 300 MB budget"
    assert balanced_rss_mb < 500.0, f"Balanced worker RSS {balanced_rss_mb:.1f} MB exceeded 500 MB budget"
