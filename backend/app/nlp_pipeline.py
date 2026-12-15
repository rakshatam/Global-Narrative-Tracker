"""Lightweight ONNX-based NLP pipeline: embeddings, extractive MMR summarization, and topic-aware stance."""

from __future__ import annotations

import json
import os
import platform
import re
import threading
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import onnxruntime as ort
import psutil
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from app.config import Settings, get_settings

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")
_WHITESPACE_RE = re.compile(r"\s+")


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=axis, keepdims=True)


def _select_minilm_onnx_filename() -> str:
    machine = platform.machine().lower()
    if any(arch in machine for arch in ("arm64", "aarch64")):
        return "onnx/model_qint8_arm64.onnx"
    return "onnx/model_quint8_avx2.onnx"


def _download_with_fallback(
    repo_id: str,
    candidates: list[str],
    cache_dir: Path,
) -> str:
    last_err: Exception | None = None
    for filename in candidates:
        try:
            return hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                cache_dir=str(cache_dir),
            )
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Could not download any of {candidates} from {repo_id}: {last_err}")


class NLPPipeline:
    """Lazy-loading ONNX NLP engine supporting nano and balanced memory profiles."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._lock = threading.Lock()
        self._emb_session: ort.InferenceSession | None = None
        self._emb_tokenizer: Tokenizer | None = None
        self._emb_input_names: set[str] = set()

        self._nli_session: ort.InferenceSession | None = None
        self._nli_tokenizer: Tokenizer | None = None
        self._nli_input_names: set[str] = set()
        self._entailment_idx: int = 1
        self._contradiction_idx: int = 0

    def _session_options(self) -> ort.SessionOptions:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.settings.ort_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if self.settings.ml_profile == "nano" or self.settings.ort_threads == 1:
            opts.enable_cpu_mem_arena = False
        return opts

    def _ensure_embedder(self) -> tuple[ort.InferenceSession, Tokenizer, set[str]]:
        if self._emb_session is not None and self._emb_tokenizer is not None:
            return self._emb_session, self._emb_tokenizer, self._emb_input_names

        with self._lock:
            if self._emb_session is None or self._emb_tokenizer is None:
                cache_dir = self.settings.model_cache_dir
                cache_dir.mkdir(parents=True, exist_ok=True)
                repo = self.settings.embedding_model_id

                tok_path = hf_hub_download(
                    repo_id=repo,
                    filename="tokenizer.json",
                    cache_dir=str(cache_dir),
                )
                onnx_path = _download_with_fallback(
                    repo,
                    [
                        _select_minilm_onnx_filename(),
                        "onnx/model_int8.onnx",
                        "onnx/model_quantized.onnx",
                        "onnx/model.onnx",
                    ],
                    cache_dir,
                )

                tok = Tokenizer.from_file(tok_path)
                tok.enable_truncation(max_length=256)
                tok.enable_padding()

                sess = ort.InferenceSession(
                    onnx_path,
                    self._session_options(),
                    providers=["CPUExecutionProvider"],
                )
                self._emb_tokenizer = tok
                self._emb_session = sess
                self._emb_input_names = {inp.name for inp in sess.get_inputs()}

        return self._emb_session, self._emb_tokenizer, self._emb_input_names

    def _ensure_nli(self) -> tuple[ort.InferenceSession, Tokenizer, set[str], int, int]:
        if self._nli_session is not None and self._nli_tokenizer is not None:
            return (
                self._nli_session,
                self._nli_tokenizer,
                self._nli_input_names,
                self._entailment_idx,
                self._contradiction_idx,
            )

        with self._lock:
            if self._nli_session is None or self._nli_tokenizer is None:
                cache_dir = self.settings.model_cache_dir
                cache_dir.mkdir(parents=True, exist_ok=True)
                repo = self.settings.nli_model_id

                cfg_path = hf_hub_download(
                    repo_id=repo, filename="config.json", cache_dir=str(cache_dir)
                )
                tok_path = hf_hub_download(
                    repo_id=repo, filename="tokenizer.json", cache_dir=str(cache_dir)
                )
                onnx_path = _download_with_fallback(
                    repo,
                    [
                        "onnx/model_quantized.onnx",
                        "onnx/model_int8.onnx",
                        "onnx/model.onnx",
                    ],
                    cache_dir,
                )

                with open(cfg_path, encoding="utf-8") as fh:
                    cfg = json.load(fh)
                id2label = {
                    int(k): str(v).lower() for k, v in cfg.get("id2label", {}).items()
                }
                ent_idx = next(
                    (idx for idx, lbl in id2label.items() if "entail" in lbl), 1
                )
                con_idx = next(
                    (idx for idx, lbl in id2label.items() if "contradict" in lbl), 0
                )

                tok = Tokenizer.from_file(tok_path)
                tok.enable_truncation(max_length=256)
                tok.enable_padding()

                sess = ort.InferenceSession(
                    onnx_path,
                    self._session_options(),
                    providers=["CPUExecutionProvider"],
                )
                self._nli_tokenizer = tok
                self._nli_session = sess
                self._nli_input_names = {inp.name for inp in sess.get_inputs()}
                self._entailment_idx = ent_idx
                self._contradiction_idx = con_idx

        return (
            self._nli_session,
            self._nli_tokenizer,
            self._nli_input_names,
            self._entailment_idx,
            self._contradiction_idx,
        )

    def embed_batch(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        """Compute L2-normalized 384-dim embeddings for a batch of texts."""
        if not texts:
            return np.empty((0, 384), dtype=np.float32)

        sess, tok, input_names = self._ensure_embedder()
        all_vectors: list[np.ndarray] = []

        for start in range(0, len(texts), batch_size):
            chunk = [t if t.strip() else " " for t in texts[start : start + batch_size]]
            encodings = tok.encode_batch(chunk)
            input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
            attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)

            feed: dict[str, np.ndarray] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            if "token_type_ids" in input_names:
                feed["token_type_ids"] = np.array([e.type_ids for e in encodings], dtype=np.int64)

            token_embeddings = sess.run(None, feed)[0]
            mask_expanded = np.expand_dims(attention_mask, axis=-1).astype(np.float32)
            summed = np.sum(token_embeddings * mask_expanded, axis=1)
            counts = np.clip(mask_expanded.sum(axis=1), a_min=1e-9, a_max=None)
            pooled = summed / counts

            norms = np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), a_min=1e-12, a_max=None)
            all_vectors.append((pooled / norms).astype(np.float32))

        return np.vstack(all_vectors)

    def get_embedding(self, text: str) -> np.ndarray:
        """Return a single 384-dim L2-normalized embedding vector."""
        return self.embed_batch([text], batch_size=1)[0]

    def summarize_text(self, text: str, topic: str | None = None, max_sentences: int = 3) -> str:
        """Extractive MMR summary reusing MiniLM embeddings (0 MB extra weights, zero hallucination)."""
        cleaned = _WHITESPACE_RE.sub(" ", (text or "").strip())
        if not cleaned:
            return ""

        raw_sentences = _SENTENCE_SPLIT_RE.split(cleaned)
        sentences: list[str] = []
        seen: set[str] = set()
        for sent in raw_sentences:
            s = sent.strip()
            if 30 <= len(s) <= 450:
                key = s.lower()
                if key not in seen:
                    seen.add(key)
                    sentences.append(s)
            if len(sentences) >= 24:
                break

        if not sentences:
            return cleaned[:480] + ("..." if len(cleaned) > 480 else "")

        if len(sentences) <= max_sentences:
            return " ".join(sentences)

        to_embed = list(sentences)
        if topic:
            to_embed.append(topic)

        embs = self.embed_batch(to_embed, batch_size=16)
        sent_embs = embs[: len(sentences)]
        centroid = np.mean(sent_embs, axis=0)
        c_norm = float(np.linalg.norm(centroid))
        if c_norm > 1e-12:
            centroid = centroid / c_norm

        relevance = sent_embs @ centroid
        if topic:
            topic_sim = sent_embs @ embs[-1]
            relevance = 0.7 * relevance + 0.3 * topic_sim

        lead_bonus = np.linspace(0.08, 0.0, len(sentences), dtype=np.float32)
        relevance = relevance + lead_bonus

        selected: list[int] = []
        candidates = list(range(len(sentences)))
        lambda_param = 0.72

        while candidates and len(selected) < max_sentences:
            if not selected:
                best_idx = max(candidates, key=lambda idx: float(relevance[idx]))
            else:
                sel_mat = sent_embs[selected]
                best_idx = max(
                    candidates,
                    key=lambda idx: float(
                        lambda_param * relevance[idx]
                        - (1.0 - lambda_param) * np.max(sel_mat @ sent_embs[idx])
                    ),
                )
            selected.append(best_idx)
            candidates.remove(best_idx)

        selected.sort()
        return " ".join(sentences[i] for i in selected)

    def summarize_batch(self, texts: list[str], topic: str | None = None) -> list[str]:
        return [self.summarize_text(text, topic=topic) for text in texts]

    def _stance_biencoder_batch(self, texts: list[str], topic: str) -> list[dict[str, Any]]:
        if not texts:
            return []
        prototypes = [
            f"Positive developments, support, growth, or praise regarding {topic}.",
            f"Negative impact, criticism, risk, opposition, or crisis regarding {topic}.",
            f"Neutral, factual, or balanced reporting about {topic}.",
        ]
        all_vecs = self.embed_batch(prototypes + texts, batch_size=16)
        proto_vecs = all_vecs[:3]
        text_vecs = all_vecs[3:]
        labels = ("positive", "negative", "neutral")

        sims = (text_vecs @ proto_vecs.T) / 0.08
        probs = _softmax(sims, axis=1)

        results: list[dict[str, Any]] = []
        for row in probs:
            best = int(np.argmax(row))
            results.append({"stance": labels[best], "confidence": float(row[best])})
        return results

    def _stance_onnx_nli_batch(self, texts: list[str], topic: str) -> list[dict[str, Any]]:
        if not texts:
            return []
        sess, tok, input_names, ent_idx, con_idx = self._ensure_nli()
        hypotheses = [
            f"This text expresses a positive or supportive stance toward {topic}.",
            f"This text expresses a negative or critical stance toward {topic}.",
            f"This text is neutral or purely informational about {topic}.",
        ]
        labels = ("positive", "negative", "neutral")
        results: list[dict[str, Any]] = []

        for start in range(0, len(texts), 3):
            chunk = texts[start : start + 3]
            pairs: list[tuple[str, str]] = []
            for text in chunk:
                premise = (text or "")[:1200] or topic
                for hyp in hypotheses:
                    pairs.append((premise, hyp))

            encodings = tok.encode_batch(pairs)
            feed: dict[str, np.ndarray] = {
                "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64),
            }
            if "token_type_ids" in input_names:
                feed["token_type_ids"] = np.array([e.type_ids for e in encodings], dtype=np.int64)

            logits = sess.run(None, feed)[0]
            scores = logits[:, ent_idx] - logits[:, con_idx]
            reshaped = scores.reshape(len(chunk), 3)
            probs = _softmax(reshaped, axis=1)

            for row in probs:
                best = int(np.argmax(row))
                results.append({"stance": labels[best], "confidence": float(row[best])})

        return results

    def _stance_hf_api(self, text: str, topic: str) -> dict[str, Any] | None:
        if not self.settings.hf_token:
            return None
        url = f"https://router.huggingface.co/hf-inference/models/{self.settings.nli_model_id}"
        headers = {"Authorization": f"Bearer {self.settings.hf_token}"}
        payload = {
            "inputs": (text or "")[:1200],
            "parameters": {
                "candidate_labels": [
                    f"positive toward {topic}",
                    f"negative toward {topic}",
                    f"neutral about {topic}",
                ],
                "multi_label": False,
            },
        }
        try:
            resp = httpx.post(url, headers=headers, json=payload, timeout=10.0)
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict) and "labels" in data and "scores" in data:
                top = str(data["labels"][0]).lower()
                stance = (
                    "positive"
                    if "positive" in top
                    else "negative"
                    if "negative" in top
                    else "neutral"
                )
                return {"stance": stance, "confidence": float(data["scores"][0])}
        except Exception:
            return None
        return None

    def get_stances_batch(self, texts: list[str], topic: str) -> list[dict[str, Any]]:
        """Classify topic-aware stance for a batch of texts."""
        if not texts:
            return []
        mode = self.settings.resolved_stance_mode
        if mode == "hf_api":
            out: list[dict[str, Any]] = []
            fallback_indices: list[int] = []
            for idx, txt in enumerate(texts):
                res = self._stance_hf_api(txt, topic)
                if res is not None:
                    out.append(res)
                else:
                    out.append({"stance": "neutral", "confidence": 0.0})
                    fallback_indices.append(idx)
            if fallback_indices:
                fb_texts = [texts[i] for i in fallback_indices]
                fb_results = self._stance_biencoder_batch(fb_texts, topic)
                for i, fb in zip(fallback_indices, fb_results):
                    out[i] = fb
            return out

        if mode == "biencoder":
            return self._stance_biencoder_batch(texts, topic)

        return self._stance_onnx_nli_batch(texts, topic)

    def get_stance(self, text: str, topic: str) -> dict[str, Any]:
        """Classify topic-aware stance for a single text."""
        return self.get_stances_batch([text], topic)[0]

    def get_status(self) -> dict[str, Any]:
        """Return lightweight status & memory telemetry without triggering model downloads."""
        rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)
        return {
            "ml_profile": self.settings.ml_profile,
            "stance_mode": self.settings.resolved_stance_mode,
            "embedding_model": self.settings.embedding_model_id,
            "nli_model": self.settings.nli_model_id,
            "embedder_loaded": self._emb_session is not None,
            "nli_loaded": self._nli_session is not None,
            "rss_mb": rss_mb,
        }
