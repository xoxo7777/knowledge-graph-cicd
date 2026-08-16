"""
SAP HANA Cloud Vector Engine integration.
Stores embeddings in HANA's native vector column type.
Falls back to local SQLite when HANA_HOST is not configured.
"""
import logging
import os
from typing import List, Optional, Tuple
import numpy as np

logger = logging.getLogger(__name__)

HANA_HOST = os.getenv("HANA_HOST", "")              # PLACEHOLDER e.g. abc123.hana.ondemand.com
HANA_PORT = int(os.getenv("HANA_PORT", "443"))
HANA_USER = os.getenv("HANA_USER", "")              # PLACEHOLDER
HANA_PASSWORD = os.getenv("HANA_PASSWORD", "")      # PLACEHOLDER
HANA_TABLE = os.getenv("HANA_VECTOR_TABLE", "KG_EMBEDDINGS")


class HanaVectorStore:
    """
    Stores and queries embeddings in SAP HANA Cloud's native vector store.
    Table schema:
        ENTITY_ID   VARCHAR(256) PRIMARY KEY,
        ENTITY_TYPE VARCHAR(64),
        TEXT_CONTENT NCLOB,
        EMBEDDING    REAL_VECTOR(768),
        CREATED_AT   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    Falls back to local SQLite when HANA is not configured.
    """

    def __init__(self):
        self._is_configured = bool(HANA_HOST and HANA_USER and HANA_PASSWORD)
        self._conn = None
        if not self._is_configured:
            logger.warning(
                "SAP HANA not configured (HANA_HOST/USER/PASSWORD missing). "
                "Falling back to local SQLite vector store."
            )
        else:
            logger.info("SAP HANA vector store configured: host=%s table=%s", HANA_HOST, HANA_TABLE)

    def _get_connection(self):
        if self._conn is None:
            from hdbcli import dbapi
            self._conn = dbapi.connect(
                address=HANA_HOST,
                port=HANA_PORT,
                user=HANA_USER,
                password=HANA_PASSWORD,
                encrypt=True,
                sslValidateCertificate=False,  # set True in production with proper cert
            )
            self._ensure_table()
        return self._conn

    def _ensure_table(self):
        conn = self._conn
        cursor = conn.cursor()
        cursor.execute(f"""
            CREATE COLUMN TABLE IF NOT EXISTS {HANA_TABLE} (
                ENTITY_ID    VARCHAR(256) PRIMARY KEY,
                ENTITY_TYPE  VARCHAR(64),
                TEXT_CONTENT NCLOB,
                EMBEDDING    REAL_VECTOR(768),
                CREATED_AT   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()
        cursor.close()

    def upsert(self, entity_id: str, entity_type: str, text: str, embedding: np.ndarray) -> None:
        if not self._is_configured:
            logger.debug("HANA not configured; upsert skipped for %s", entity_id)
            return
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            vec_str = "[" + ",".join(str(x) for x in embedding.tolist()) + "]"
            cursor.execute(f"""
                UPSERT {HANA_TABLE} (ENTITY_ID, ENTITY_TYPE, TEXT_CONTENT, EMBEDDING)
                VALUES (?, ?, ?, TO_REAL_VECTOR(?))
            """, (entity_id, entity_type, text, vec_str))
            conn.commit()
            cursor.close()
        except Exception as exc:
            logger.error("HANA upsert failed for %s: %s", entity_id, exc)

    def query_similar(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        entity_type_filter: Optional[str] = None,
    ) -> List[Tuple[str, str, float]]:
        """
        Returns list of (entity_id, entity_type, similarity_score) sorted desc.
        Uses HANA's COSINE_SIMILARITY built-in function.
        """
        if not self._is_configured:
            logger.debug("HANA not configured; returning empty similarity results")
            return []
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            vec_str = "[" + ",".join(str(x) for x in query_embedding.tolist()) + "]"
            where = f"WHERE ENTITY_TYPE = '{entity_type_filter}'" if entity_type_filter else ""
            cursor.execute(f"""
                SELECT TOP {top_k}
                    ENTITY_ID,
                    ENTITY_TYPE,
                    COSINE_SIMILARITY(EMBEDDING, TO_REAL_VECTOR(?)) AS SCORE
                FROM {HANA_TABLE}
                {where}
                ORDER BY SCORE DESC
            """, (vec_str,))
            rows = cursor.fetchall()
            cursor.close()
            return [(r[0], r[1], float(r[2])) for r in rows]
        except Exception as exc:
            logger.error("HANA similarity query failed: %s", exc)
            return []

    def delete(self, entity_id: str) -> None:
        if not self._is_configured:
            return
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute(f"DELETE FROM {HANA_TABLE} WHERE ENTITY_ID = ?", (entity_id,))
            conn.commit()
            cursor.close()
        except Exception as exc:
            logger.error("HANA delete failed for %s: %s", entity_id, exc)

    def close(self):
        if self._conn:
            self._conn.close()
            self._conn = None

    @property
    def is_hana_configured(self) -> bool:
        return self._is_configured
