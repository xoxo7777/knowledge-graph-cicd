"""
SAP AI Core embedding client.
Falls back to local sentence-transformers when SAP_AI_CORE_BASE_URL is not set.
"""
import logging
import os
from typing import List
import numpy as np

logger = logging.getLogger(__name__)

SAP_AI_CORE_BASE_URL = os.getenv("SAP_AI_CORE_BASE_URL", "")  # PLACEHOLDER
SAP_AI_CORE_TOKEN = os.getenv("SAP_AI_CORE_TOKEN", "")         # PLACEHOLDER
SAP_AI_CORE_DEPLOYMENT_ID = os.getenv("SAP_AI_CORE_DEPLOYMENT_ID", "")  # PLACEHOLDER
SAP_AI_CORE_RESOURCE_GROUP = os.getenv("SAP_AI_CORE_RESOURCE_GROUP", "default")


class SapAiCoreEmbeddingClient:
    """
    Wraps SAP AI Core inference endpoint for text embeddings (768-dim).
    If SAP_AI_CORE_BASE_URL is not configured, transparently falls back
    to the local sentence-transformers EmbeddingService.
    """

    def __init__(self):
        self._is_configured = bool(SAP_AI_CORE_BASE_URL and SAP_AI_CORE_TOKEN and SAP_AI_CORE_DEPLOYMENT_ID)
        self._fallback = None
        if not self._is_configured:
            logger.warning(
                "SAP AI Core not configured (SAP_AI_CORE_BASE_URL/TOKEN/DEPLOYMENT_ID missing). "
                "Falling back to local sentence-transformers."
            )
        else:
            logger.info("SAP AI Core embedding client configured: deployment=%s", SAP_AI_CORE_DEPLOYMENT_ID)

    def _get_fallback(self):
        if self._fallback is None:
            from src.graph.embeddings import EmbeddingService
            self._fallback = EmbeddingService()
        return self._fallback

    def encode(self, text: str) -> np.ndarray:
        if not self._is_configured:
            return self._get_fallback().encode(text)
        return self._call_sap_ai_core([text])[0]

    def encode_batch(self, texts: List[str]) -> np.ndarray:
        if not self._is_configured:
            return self._get_fallback().encode_batch(texts)
        return self._call_sap_ai_core(texts)

    def _call_sap_ai_core(self, texts: List[str]) -> np.ndarray:
        """
        POST to SAP AI Core inference endpoint.
        Endpoint: {base_url}/v2/inference/deployments/{deployment_id}/predictions
        Headers: AI-Resource-Group, Authorization: Bearer {token}
        Body: {"inputs": texts}
        Response: {"embeddings": [[float, ...]]}
        """
        import requests

        url = f"{SAP_AI_CORE_BASE_URL}/v2/inference/deployments/{SAP_AI_CORE_DEPLOYMENT_ID}/predictions"
        headers = {
            "Authorization": f"Bearer {SAP_AI_CORE_TOKEN}",
            "AI-Resource-Group": SAP_AI_CORE_RESOURCE_GROUP,
            "Content-Type": "application/json",
        }
        payload = {"inputs": texts}

        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            embeddings = np.array(data["embeddings"], dtype=np.float32)
            # L2-normalize
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            return embeddings / norms
        except Exception as exc:
            logger.error("SAP AI Core call failed: %s — falling back to local model", exc)
            return self._get_fallback().encode_batch(texts)

    @property
    def is_sap_configured(self) -> bool:
        return self._is_configured
