"""
Embedding service using sentence-transformers.
Provides semantic similarity for CI/CD failure resolution matching.
"""
import logging
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_MODEL_NAME = "all-MiniLM-L6-v2"


class EmbeddingService:
    """
    Wraps sentence-transformers to encode text and compute cosine similarity.
    Lazy-loads the model on first use to keep import time fast.
    """

    def __init__(self, model_name: str = _MODEL_NAME):
        self.model_name = model_name
        self._model = None

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            logger.info("Loading sentence-transformer model: %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)
            logger.info("Model loaded.")

    def encode(self, text: str) -> np.ndarray:
        """Encode a single text string into a dense vector."""
        self._load_model()
        embedding = self._model.encode(text, convert_to_numpy=True, normalize_embeddings=True)
        return embedding.astype(np.float32)

    def encode_batch(self, texts: List[str]) -> np.ndarray:
        """Encode multiple texts in a single forward pass (efficient)."""
        self._load_model()
        embeddings = self._model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            batch_size=32,
            show_progress_bar=False,
        )
        return embeddings.astype(np.float32)

    def cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """
        Compute cosine similarity between two L2-normalized vectors.
        Returns a float in [-1, 1]; 1.0 = identical direction.
        """
        a = np.array(a, dtype=np.float32).flatten()
        b = np.array(b, dtype=np.float32).flatten()
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))

    def find_similar(
        self,
        query: str,
        candidates: List[Tuple[str, str]],  # list of (id, text)
        top_k: int = 5,
    ) -> List[Tuple[str, float]]:
        """
        Find the top-k most similar candidates to the query text.

        Args:
            query: The query text (e.g., an error description).
            candidates: List of (id, text) pairs to rank.
            top_k: Number of top results to return.

        Returns:
            List of (id, similarity_score) sorted descending.
        """
        if not candidates:
            return []

        query_vec = self.encode(query)
        ids = [c[0] for c in candidates]
        texts = [c[1] for c in candidates]
        candidate_vecs = self.encode_batch(texts)

        # Batch cosine similarity: dot product of normalized vectors
        similarities = candidate_vecs @ query_vec  # shape: (N,)

        ranked = sorted(
            zip(ids, similarities.tolist()),
            key=lambda x: x[1],
            reverse=True,
        )
        return ranked[:top_k]

    def similarity_matrix(self, texts: List[str]) -> np.ndarray:
        """
        Compute pairwise cosine similarity matrix for a list of texts.
        Returns an (N x N) numpy array.
        """
        vecs = self.encode_batch(texts)
        # vecs are L2-normalized, so dot product == cosine similarity
        return (vecs @ vecs.T).astype(np.float32)


def get_embedding_service(prefer_sap: bool = True):
    """
    Returns SapAiCoreEmbeddingClient if SAP AI Core is configured,
    otherwise falls back to the local EmbeddingService.
    """
    if prefer_sap:
        from src.graph.sap_ai_core import SapAiCoreEmbeddingClient
        client = SapAiCoreEmbeddingClient()
        if client.is_sap_configured:
            return client
    return EmbeddingService()
