"""Tests for deterministic clustering and numerical edge cases."""

from __future__ import annotations

import numpy as np

from app.narrative_clusterer import NarrativeClusterer, safe_normalize


def test_similar_vectors_share_cluster():
    clusterer = NarrativeClusterer(vector_dim=8)
    v1 = np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    v2 = np.array([0.95, 0.1, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    v3 = np.array([0, 0, 0, 0, 1, 0, 0, 0], dtype=np.float32)

    c1 = clusterer.assign_and_insert("doc1", v1, threshold=0.60)
    c2 = clusterer.assign_and_insert("doc2", v2, threshold=0.60)
    c3 = clusterer.assign_and_insert("doc3", v3, threshold=0.60)

    assert c1 == c2
    assert c3 != c1
    assert clusterer.stats()["cluster_count"] == 2
    assert "doc1" in clusterer.query(v2)


def test_zero_norm_vector_does_not_crash():
    clusterer = NarrativeClusterer(vector_dim=4)
    zero = np.zeros(4, dtype=np.float32)
    normed, valid = safe_normalize(zero)
    assert valid is False
    assert np.all(normed == 0.0)

    cid = clusterer.assign_and_insert("zero_doc", zero)
    assert len(cid) == 8
    assert clusterer.query(zero) == []


def test_rehydrate_and_lsh_branch():
    clusterer = NarrativeClusterer(vector_dim=8, exact_cutoff=2)
    items = [
        ("a", np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32), "cluster-a"),
        ("b", np.array([0, 1, 0, 0, 0, 0, 0, 0], dtype=np.float32), "cluster-b"),
        ("c", np.array([0, 0, 1, 0, 0, 0, 0, 0], dtype=np.float32), "cluster-c"),
    ]
    loaded = clusterer.load_existing(items)
    assert loaded == 3
    near_a = np.array([0.99, 0.05, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    assert clusterer.assign_and_insert("d", near_a, threshold=0.60) == "cluster-a"
