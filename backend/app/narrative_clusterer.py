"""Deterministic, thread-safe narrative clustering using vectorized cosine similarity and SimHash LSH."""

from __future__ import annotations

import threading
import uuid

import numpy as np


def safe_normalize(vec: np.ndarray) -> tuple[np.ndarray, bool]:
    """L2-normalize a 1D float32 vector; returns (normalized, is_valid)."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(norm) or norm < 1e-12:
        return np.zeros_like(arr, dtype=np.float32), False
    return (arr / norm).astype(np.float32), True


class NarrativeClusterer:
    """Thread-safe cosine + seeded SimHash LSH clusterer without external C++ dependencies."""

    def __init__(
        self,
        vector_dim: int = 384,
        num_bands: int = 16,
        rows_per_band: int = 8,
        seed: int = 42,
        exact_cutoff: int = 2000,
    ) -> None:
        self.vector_dim = vector_dim
        self.num_bands = num_bands
        self.rows_per_band = rows_per_band
        self.num_bits = num_bands * rows_per_band
        self.exact_cutoff = exact_cutoff
        self._lock = threading.RLock()

        rng = np.random.default_rng(seed)
        self._hyperplanes = rng.standard_normal(
            (vector_dim, self.num_bits), dtype=np.float32
        )
        self._bit_weights = 1 << np.arange(rows_per_band, dtype=np.uint32)

        self._doc_ids: list[str] = []
        self._doc_index: dict[str, int] = {}
        self._doc_clusters: dict[str, str] = {}
        self._vectors: list[np.ndarray] = []
        self._matrix_cache: np.ndarray | None = None
        self._buckets: list[dict[int, list[int]]] = [{} for _ in range(num_bands)]

    def _band_keys(self, norm_vec: np.ndarray) -> list[int]:
        bits = (norm_vec @ self._hyperplanes) > 0
        reshaped = bits.reshape(self.num_bands, self.rows_per_band).astype(np.uint32)
        packed = reshaped @ self._bit_weights
        return packed.tolist()

    def clear(self) -> None:
        with self._lock:
            self._doc_ids.clear()
            self._doc_index.clear()
            self._doc_clusters.clear()
            self._vectors.clear()
            self._matrix_cache = None
            self._buckets = [{} for _ in range(self.num_bands)]

    def _get_matrix(self) -> np.ndarray:
        if self._matrix_cache is None:
            if not self._vectors:
                self._matrix_cache = np.empty((0, self.vector_dim), dtype=np.float32)
            else:
                self._matrix_cache = np.vstack(self._vectors).astype(np.float32)
        return self._matrix_cache

    def query(self, embedding: np.ndarray, top_k: int = 20) -> list[str]:
        """Return candidate doc_ids ordered by cosine similarity."""
        norm_vec, valid = safe_normalize(embedding)
        if not valid:
            return []

        with self._lock:
            n = len(self._doc_ids)
            if n == 0:
                return []

            if n <= self.exact_cutoff:
                mat = self._get_matrix()
                sims = mat @ norm_vec
                order = np.argsort(sims)[::-1][:top_k]
                return [self._doc_ids[int(i)] for i in order if sims[int(i)] > 0.0]

            cand_indices: set[int] = set()
            for band_idx, key in enumerate(self._band_keys(norm_vec)):
                cand_indices.update(self._buckets[band_idx].get(key, ()))

            if not cand_indices:
                return []

            idx_list = list(cand_indices)
            mat = self._get_matrix()[idx_list]
            sims = mat @ norm_vec
            order = np.argsort(sims)[::-1][:top_k]
            return [self._doc_ids[idx_list[int(i)]] for i in order]

    def assign_and_insert(
        self,
        doc_id: str,
        embedding: np.ndarray,
        threshold: float = 0.60,
        preferred_cluster_id: str | None = None,
    ) -> str:
        """Find best matching cluster > threshold or assign a new one, then insert."""
        norm_vec, valid = safe_normalize(embedding)
        with self._lock:
            if doc_id in self._doc_clusters:
                return self._doc_clusters[doc_id]

            cluster_id: str | None = preferred_cluster_id
            if valid and self._vectors and cluster_id is None:
                n = len(self._doc_ids)
                if n <= self.exact_cutoff:
                    mat = self._get_matrix()
                    sims = mat @ norm_vec
                    best_idx = int(np.argmax(sims))
                    if float(sims[best_idx]) > threshold:
                        cluster_id = self._doc_clusters[self._doc_ids[best_idx]]
                else:
                    cand_indices: set[int] = set()
                    for band_idx, key in enumerate(self._band_keys(norm_vec)):
                        cand_indices.update(self._buckets[band_idx].get(key, ()))
                    if cand_indices:
                        idx_list = list(cand_indices)
                        mat = self._get_matrix()[idx_list]
                        sims = mat @ norm_vec
                        best_pos = int(np.argmax(sims))
                        if float(sims[best_pos]) > threshold:
                            cluster_id = self._doc_clusters[self._doc_ids[idx_list[best_pos]]]

            if not cluster_id:
                cluster_id = uuid.uuid4().hex[:8]

            if valid:
                idx = len(self._doc_ids)
                self._doc_ids.append(doc_id)
                self._doc_index[doc_id] = idx
                self._vectors.append(norm_vec)
                self._matrix_cache = None
                for band_idx, key in enumerate(self._band_keys(norm_vec)):
                    self._buckets[band_idx].setdefault(key, []).append(idx)

            self._doc_clusters[doc_id] = cluster_id
            return cluster_id

    def load_existing(self, items: list[tuple[str, np.ndarray, str]]) -> int:
        """Rehydrate cluster state from persisted (doc_id, vector, cluster_id) tuples."""
        loaded = 0
        with self._lock:
            for doc_id, vec, cluster_id in items:
                if not doc_id or not cluster_id or doc_id in self._doc_clusters:
                    continue
                self.assign_and_insert(
                    doc_id=doc_id,
                    embedding=vec,
                    preferred_cluster_id=cluster_id,
                )
                loaded += 1
        return loaded

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "indexed_docs": len(self._doc_ids),
                "cluster_count": len(set(self._doc_clusters.values())),
                "num_bands": self.num_bands,
                "rows_per_band": self.rows_per_band,
            }
