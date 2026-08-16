"""
Tests for EmbeddingService: cosine similarity correctness, find_similar ordering.
Uses the real sentence-transformers model to ensure embeddings actually load.
"""
import sys
import os

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.graph.embeddings import EmbeddingService


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def emb():
    """Single EmbeddingService instance shared across all tests in this module
    (model load is expensive, so we load it once)."""
    service = EmbeddingService()
    # Trigger lazy load now so individual tests don't time out
    service.encode("warm up")
    return service


# ---------------------------------------------------------------------------
# encode
# ---------------------------------------------------------------------------

class TestEncode:
    def test_returns_numpy_array(self, emb):
        vec = emb.encode("test string")
        assert isinstance(vec, np.ndarray)

    def test_returns_correct_dtype(self, emb):
        vec = emb.encode("test string")
        assert vec.dtype == np.float32

    def test_non_empty_output(self, emb):
        vec = emb.encode("some error message")
        assert vec.shape[0] > 0

    def test_deterministic(self, emb):
        v1 = emb.encode("OutOfMemoryError Java heap space")
        v2 = emb.encode("OutOfMemoryError Java heap space")
        np.testing.assert_array_almost_equal(v1, v2, decimal=5)

    def test_different_texts_produce_different_vectors(self, emb):
        v1 = emb.encode("OOMKilled pod in Kubernetes")
        v2 = emb.encode("Database connection timeout PostgreSQL")
        assert not np.allclose(v1, v2, atol=1e-3)


# ---------------------------------------------------------------------------
# cosine_similarity
# ---------------------------------------------------------------------------

class TestCosineSimilarity:
    def test_identical_vectors_score_one(self, emb):
        v = np.array([1.0, 0.5, 0.3], dtype=np.float32)
        sim = emb.cosine_similarity(v, v)
        assert sim == pytest.approx(1.0, abs=1e-5)

    def test_orthogonal_vectors_score_zero(self, emb):
        a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        sim = emb.cosine_similarity(a, b)
        assert sim == pytest.approx(0.0, abs=1e-5)

    def test_opposite_vectors_score_minus_one(self, emb):
        a = np.array([1.0, 0.0], dtype=np.float32)
        b = np.array([-1.0, 0.0], dtype=np.float32)
        sim = emb.cosine_similarity(a, b)
        assert sim == pytest.approx(-1.0, abs=1e-5)

    def test_zero_vector_returns_zero(self, emb):
        a = np.zeros(5, dtype=np.float32)
        b = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
        sim = emb.cosine_similarity(a, b)
        assert sim == 0.0

    def test_range_is_minus_one_to_one(self, emb):
        v1 = emb.encode("Kubernetes OOMKilled pod restart")
        v2 = emb.encode("Redis connection pool exhausted timeout")
        sim = emb.cosine_similarity(v1, v2)
        assert -1.0 <= sim <= 1.0

    def test_similar_texts_higher_similarity_than_dissimilar(self, emb):
        base = emb.encode("OutOfMemoryError Java heap space OOMKilled")
        similar = emb.encode("Java heap exhausted memory limit exceeded OOMKilled")
        different = emb.encode("Database connection timeout PostgreSQL HikariCP")
        sim_close = emb.cosine_similarity(base, similar)
        sim_far = emb.cosine_similarity(base, different)
        assert sim_close > sim_far


# ---------------------------------------------------------------------------
# find_similar
# ---------------------------------------------------------------------------

class TestFindSimilar:
    def test_returns_list(self, emb):
        candidates = [("id1", "OOMKilled pod"), ("id2", "connection timeout")]
        results = emb.find_similar("memory error", candidates, top_k=2)
        assert isinstance(results, list)

    def test_returns_tuples_of_id_and_score(self, emb):
        candidates = [("id1", "OOMKilled pod"), ("id2", "connection timeout")]
        results = emb.find_similar("memory error", candidates, top_k=2)
        for item in results:
            assert len(item) == 2
            assert isinstance(item[0], str)
            assert isinstance(item[1], float)

    def test_empty_candidates_returns_empty(self, emb):
        results = emb.find_similar("any query", [], top_k=5)
        assert results == []

    def test_top_k_respected(self, emb):
        candidates = [(f"id{i}", f"resolution text number {i}") for i in range(10)]
        results = emb.find_similar("error query", candidates, top_k=3)
        assert len(results) <= 3

    def test_results_sorted_descending_by_score(self, emb):
        candidates = [
            ("oom-res",   "Increase JVM heap size, set -Xmx flag, memory limit"),
            ("net-res",   "Update NetworkPolicy egress rules to allow traffic"),
            ("cfg-res",   "Add missing environment variable to deployment manifest"),
            ("disk-res",  "Clean Docker artifacts, resize EBS volume, logrotate"),
            ("conn-res",  "Increase connection pool size, add retry with backoff"),
        ]
        query = "OutOfMemoryError Java heap space OOMKilled pod"
        results = emb.find_similar(query, candidates, top_k=5)
        scores = [r[1] for r in results]
        assert scores == sorted(scores, reverse=True), "Results must be sorted descending"

    def test_oom_error_ranks_oom_resolution_higher(self, emb):
        candidates = [
            ("oom-res",  "Increase JVM heap size and Kubernetes memory limit to fix OOMKilled"),
            ("conn-res", "Fix database connection pool timeout with exponential backoff retry"),
            ("cfg-res",  "Add missing environment variable DATABASE_URL to deployment"),
        ]
        query = "Pod OOMKilled java.lang.OutOfMemoryError Java heap space"
        results = emb.find_similar(query, candidates, top_k=3)
        top_id = results[0][0]
        assert top_id == "oom-res", (
            f"Expected 'oom-res' as top result for OOM query, got '{top_id}'"
        )

    def test_connection_error_ranks_connection_resolution_higher(self, emb):
        candidates = [
            ("oom-res",  "Increase JVM heap memory to fix OOMKilled pod restarts"),
            ("conn-res", "Fix HikariCP connection pool timeout, increase pool size for PostgreSQL"),
            ("cfg-res",  "Create Kubernetes ConfigMap with required application configuration"),
        ]
        query = "HikariPool connection not available, request timed out after 30000ms PostgreSQL"
        results = emb.find_similar(query, candidates, top_k=3)
        top_id = results[0][0]
        assert top_id == "conn-res", (
            f"Expected 'conn-res' as top result for connection timeout query, got '{top_id}'"
        )

    def test_scores_between_neg_one_and_one(self, emb):
        candidates = [("r1", "memory error resolution"), ("r2", "network policy fix")]
        results = emb.find_similar("disk full no space left", candidates, top_k=2)
        for _, score in results:
            assert -1.0 <= score <= 1.0


# ---------------------------------------------------------------------------
# encode_batch
# ---------------------------------------------------------------------------

class TestEncodeBatch:
    def test_batch_matches_individual_encoding(self, emb):
        texts = ["OOMKilled", "connection timeout", "disk pressure"]
        batch_vecs = emb.encode_batch(texts)
        for i, text in enumerate(texts):
            individual = emb.encode(text)
            np.testing.assert_array_almost_equal(batch_vecs[i], individual, decimal=4)

    def test_batch_shape(self, emb):
        texts = ["a", "b", "c", "d"]
        batch = emb.encode_batch(texts)
        assert batch.shape[0] == 4
        assert batch.ndim == 2
