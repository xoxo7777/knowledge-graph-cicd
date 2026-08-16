"""
SQLite persistence layer for the Knowledge Graph CI/CD system.
Saves and loads graph nodes, edges, tickets, and builds.
"""
import json
import logging
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS graph_nodes (
    node_id     TEXT PRIMARY KEY,
    node_type   TEXT NOT NULL,
    attributes  TEXT NOT NULL,   -- JSON blob
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS graph_edges (
    src         TEXT NOT NULL,
    dst         TEXT NOT NULL,
    rel_type    TEXT NOT NULL,
    attributes  TEXT NOT NULL,   -- JSON blob
    PRIMARY KEY (src, dst, rel_type)
);

CREATE TABLE IF NOT EXISTS jira_tickets (
    id          TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    description TEXT NOT NULL,
    labels      TEXT NOT NULL,   -- JSON array
    resolution  TEXT NOT NULL,
    resolved_by TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    priority    TEXT,
    component   TEXT,
    status      TEXT
);

CREATE TABLE IF NOT EXISTS jenkins_builds (
    id               TEXT PRIMARY KEY,
    job_name         TEXT NOT NULL,
    status           TEXT NOT NULL,
    error_log        TEXT NOT NULL,
    build_url        TEXT,
    triggered_by     TEXT,
    created_at       TEXT NOT NULL,
    duration_seconds INTEGER,
    branch           TEXT,
    stage_failed     TEXT
);

CREATE TABLE IF NOT EXISTS resolutions (
    id           TEXT PRIMARY KEY,
    description  TEXT NOT NULL,
    steps        TEXT NOT NULL,  -- JSON array
    success_rate REAL NOT NULL,
    used_count   INTEGER NOT NULL,
    error_type   TEXT,
    component    TEXT,
    created_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS feedback (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    resolution_id   TEXT NOT NULL,
    was_helpful     INTEGER NOT NULL,  -- 1 or 0
    recorded_at     TEXT NOT NULL
);
"""


class GraphDatabase:
    """
    SQLite-backed persistence for the Knowledge Graph.
    Thread-safe via check_same_thread=False (Flask handles its own threading).
    """

    def __init__(self, db_path: str = "cicd_knowledge_graph.db"):
        self.db_path = db_path
        self._conn: Optional[sqlite3.Connection] = None

    def connect(self):
        """Open the database connection and ensure schema exists."""
        self._conn = sqlite3.connect(
            self.db_path, check_same_thread=False, detect_types=sqlite3.PARSE_DECLTYPES
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()
        logger.info("Connected to SQLite: %s", self.db_path)

    def close(self):
        if self._conn:
            self._conn.close()
            self._conn = None

    def _conn_or_raise(self) -> sqlite3.Connection:
        if self._conn is None:
            self.connect()
        return self._conn

    # -----------------------------------------------------------------------
    # Graph nodes
    # -----------------------------------------------------------------------

    def save_node(self, node_id: str, node_type: str, attributes: Dict[str, Any]):
        """Upsert a graph node."""
        conn = self._conn_or_raise()
        created_at = attributes.get("created_at", datetime.utcnow().isoformat())
        # Remove created_at from the blob to avoid duplication
        attrs_copy = {k: v for k, v in attributes.items() if k != "created_at"}
        conn.execute(
            """
            INSERT INTO graph_nodes (node_id, node_type, attributes, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(node_id) DO UPDATE SET
                node_type  = excluded.node_type,
                attributes = excluded.attributes
            """,
            (node_id, node_type, json.dumps(attrs_copy, default=str), created_at),
        )
        conn.commit()

    def load_nodes(self) -> List[Tuple[str, str, Dict[str, Any]]]:
        """Load all graph nodes. Returns list of (node_id, node_type, attributes)."""
        conn = self._conn_or_raise()
        rows = conn.execute(
            "SELECT node_id, node_type, attributes, created_at FROM graph_nodes"
        ).fetchall()
        result = []
        for row in rows:
            attrs = json.loads(row["attributes"])
            attrs["created_at"] = row["created_at"]
            result.append((row["node_id"], row["node_type"], attrs))
        return result

    def delete_node(self, node_id: str):
        conn = self._conn_or_raise()
        conn.execute("DELETE FROM graph_nodes WHERE node_id = ?", (node_id,))
        conn.commit()

    # -----------------------------------------------------------------------
    # Graph edges
    # -----------------------------------------------------------------------

    def save_edge(self, src: str, dst: str, rel_type: str, attributes: Dict[str, Any]):
        """Upsert a graph edge."""
        conn = self._conn_or_raise()
        conn.execute(
            """
            INSERT INTO graph_edges (src, dst, rel_type, attributes)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(src, dst, rel_type) DO UPDATE SET
                attributes = excluded.attributes
            """,
            (src, dst, rel_type, json.dumps(attributes, default=str)),
        )
        conn.commit()

    def load_edges(self) -> List[Tuple[str, str, str, Dict[str, Any]]]:
        """Load all graph edges. Returns list of (src, dst, rel_type, attributes)."""
        conn = self._conn_or_raise()
        rows = conn.execute(
            "SELECT src, dst, rel_type, attributes FROM graph_edges"
        ).fetchall()
        return [
            (row["src"], row["dst"], row["rel_type"], json.loads(row["attributes"]))
            for row in rows
        ]

    # -----------------------------------------------------------------------
    # Jira tickets
    # -----------------------------------------------------------------------

    def save_ticket(self, ticket_dict: Dict[str, Any]):
        conn = self._conn_or_raise()
        conn.execute(
            """
            INSERT INTO jira_tickets (id, title, description, labels, resolution,
                resolved_by, created_at, priority, component, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                title       = excluded.title,
                resolution  = excluded.resolution
            """,
            (
                ticket_dict["id"],
                ticket_dict["title"],
                ticket_dict["description"],
                json.dumps(ticket_dict.get("labels", [])),
                ticket_dict.get("resolution", ""),
                ticket_dict.get("resolved_by", ""),
                ticket_dict.get("created_at", ""),
                ticket_dict.get("priority", ""),
                ticket_dict.get("component", ""),
                ticket_dict.get("status", ""),
            ),
        )
        conn.commit()

    def load_tickets(self) -> List[Dict[str, Any]]:
        conn = self._conn_or_raise()
        rows = conn.execute("SELECT * FROM jira_tickets").fetchall()
        result = []
        for row in rows:
            d = dict(row)
            d["labels"] = json.loads(d["labels"])
            result.append(d)
        return result

    # -----------------------------------------------------------------------
    # Jenkins builds
    # -----------------------------------------------------------------------

    def save_build(self, build_dict: Dict[str, Any]):
        conn = self._conn_or_raise()
        conn.execute(
            """
            INSERT INTO jenkins_builds (id, job_name, status, error_log, build_url,
                triggered_by, created_at, duration_seconds, branch, stage_failed)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET status = excluded.status
            """,
            (
                build_dict["id"],
                build_dict["job_name"],
                build_dict["status"],
                build_dict.get("error_log", ""),
                build_dict.get("build_url", ""),
                build_dict.get("triggered_by", ""),
                build_dict.get("created_at", ""),
                build_dict.get("duration_seconds", 0),
                build_dict.get("branch", ""),
                build_dict.get("stage_failed", ""),
            ),
        )
        conn.commit()

    def load_builds(self) -> List[Dict[str, Any]]:
        conn = self._conn_or_raise()
        rows = conn.execute("SELECT * FROM jenkins_builds").fetchall()
        return [dict(row) for row in rows]

    # -----------------------------------------------------------------------
    # Resolutions
    # -----------------------------------------------------------------------

    def save_resolution(self, res_dict: Dict[str, Any]):
        conn = self._conn_or_raise()
        conn.execute(
            """
            INSERT INTO resolutions (id, description, steps, success_rate, used_count,
                error_type, component, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                success_rate = excluded.success_rate,
                used_count   = excluded.used_count
            """,
            (
                res_dict["id"],
                res_dict["description"],
                json.dumps(res_dict.get("steps", [])),
                res_dict.get("success_rate", 0.0),
                res_dict.get("used_count", 0),
                res_dict.get("error_type", ""),
                res_dict.get("component", ""),
                res_dict.get("created_at", ""),
            ),
        )
        conn.commit()

    def load_resolutions(self) -> List[Dict[str, Any]]:
        conn = self._conn_or_raise()
        rows = conn.execute("SELECT * FROM resolutions").fetchall()
        result = []
        for row in rows:
            d = dict(row)
            d["steps"] = json.loads(d["steps"])
            result.append(d)
        return result

    def update_resolution_success_rate(self, resolution_id: str, new_rate: float, new_count: int):
        conn = self._conn_or_raise()
        conn.execute(
            "UPDATE resolutions SET success_rate = ?, used_count = ? WHERE id = ?",
            (new_rate, new_count, resolution_id),
        )
        conn.commit()

    # -----------------------------------------------------------------------
    # Feedback
    # -----------------------------------------------------------------------

    def record_feedback(self, resolution_id: str, was_helpful: bool):
        conn = self._conn_or_raise()
        conn.execute(
            "INSERT INTO feedback (resolution_id, was_helpful, recorded_at) VALUES (?, ?, ?)",
            (resolution_id, 1 if was_helpful else 0, datetime.utcnow().isoformat()),
        )
        conn.commit()

    def get_feedback_summary(self, resolution_id: str) -> Dict[str, int]:
        conn = self._conn_or_raise()
        row = conn.execute(
            """
            SELECT
                SUM(was_helpful) as helpful,
                SUM(1 - was_helpful) as not_helpful
            FROM feedback
            WHERE resolution_id = ?
            """,
            (resolution_id,),
        ).fetchone()
        return {
            "helpful": row["helpful"] or 0,
            "not_helpful": row["not_helpful"] or 0,
        }

    # -----------------------------------------------------------------------
    # Bulk graph persistence
    # -----------------------------------------------------------------------

    def save_graph(self, graph_data: Dict[str, Any]):
        """Persist a full graph snapshot (nodes + edges)."""
        for node in graph_data.get("nodes", []):
            node_id = node["id"]
            node_type = node.get("node_type", "UNKNOWN")
            attrs = {k: v for k, v in node.items() if k not in ("id", "node_type")}
            self.save_node(node_id, node_type, attrs)

        for link in graph_data.get("links", []):
            src = link["source"]
            dst = link["target"]
            rel_type = link.get("rel_type", "UNKNOWN")
            attrs = {k: v for k, v in link.items() if k not in ("source", "target", "rel_type")}
            self.save_edge(src, dst, rel_type, attrs)

    def load_graph_into(self, kg) -> None:
        """
        Load persisted nodes and edges back into a KnowledgeGraph instance.
        Intended for warm-start on server restart.
        """
        from src.graph.knowledge_graph import NodeType

        for node_id, node_type, attrs in self.load_nodes():
            kg._add_node(node_id, node_type, **attrs)

        for src, dst, rel_type, attrs in self.load_edges():
            if src in kg.graph and dst in kg.graph:
                kg._add_edge(src, dst, rel_type, **attrs)

        logger.info(
            "Loaded graph from DB: %d nodes, %d edges",
            kg.graph.number_of_nodes(),
            kg.graph.number_of_edges(),
        )
