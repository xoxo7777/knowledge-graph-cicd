"""
Knowledge Graph implementation using NetworkX DiGraph.
Manages CI/CD failure nodes and their relationships.
"""
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx

from src.graph.models import JenkinsBuild, JiraTicket, Resolution

logger = logging.getLogger(__name__)


class NodeType:
    ERROR = "ERROR"
    RESOLUTION = "RESOLUTION"
    COMPONENT = "COMPONENT"
    DEVELOPER = "DEVELOPER"
    BUILD_JOB = "BUILD_JOB"
    TICKET = "TICKET"


class RelType:
    CAUSED_BY = "CAUSED_BY"
    RESOLVED_BY = "RESOLVED_BY"
    AFFECTS = "AFFECTS"
    FIXED_IN = "FIXED_IN"
    TRIGGERED_BY = "TRIGGERED_BY"
    SIMILAR_TO = "SIMILAR_TO"
    PART_OF = "PART_OF"


class KnowledgeGraph:
    """
    Knowledge Graph for CI/CD failure resolution.

    Nodes: ERROR, RESOLUTION, COMPONENT, DEVELOPER, BUILD_JOB, TICKET
    Edges: CAUSED_BY, RESOLVED_BY, AFFECTS, FIXED_IN, TRIGGERED_BY, SIMILAR_TO
    """

    def __init__(self):
        self.graph = nx.DiGraph()
        self._embeddings: Dict[str, Any] = {}  # node_id -> embedding vector
        self._timestamps: Dict[str, datetime] = {}  # node_id -> created_at

    # -----------------------------------------------------------------------
    # Node addition helpers
    # -----------------------------------------------------------------------

    def _add_node(self, node_id: str, node_type: str, **attrs):
        self.graph.add_node(node_id, node_type=node_type, **attrs)
        if "created_at" in attrs:
            ts = attrs["created_at"]
            if isinstance(ts, str):
                ts = datetime.fromisoformat(ts)
            self._timestamps[node_id] = ts
        else:
            self._timestamps[node_id] = datetime.utcnow()

    def _add_edge(self, src: str, dst: str, rel_type: str, **attrs):
        self.graph.add_edge(src, dst, rel_type=rel_type, **attrs)

    # -----------------------------------------------------------------------
    # Public API: add domain objects
    # -----------------------------------------------------------------------

    def add_ticket(self, ticket: JiraTicket):
        """Add a JiraTicket and its related component/developer nodes."""
        self._add_node(
            ticket.id,
            NodeType.TICKET,
            title=ticket.title,
            description=ticket.description,
            labels=ticket.labels,
            priority=ticket.priority,
            status=ticket.status,
            created_at=ticket.created_at.isoformat(),
        )

        # Ensure component node exists
        if ticket.component:
            comp_id = f"COMP:{ticket.component}"
            if comp_id not in self.graph:
                self._add_node(comp_id, NodeType.COMPONENT, name=ticket.component)
            self._add_edge(ticket.id, comp_id, RelType.AFFECTS)

        # Ensure developer node exists
        if ticket.resolved_by:
            dev_id = f"DEV:{ticket.resolved_by}"
            if dev_id not in self.graph:
                self._add_node(dev_id, NodeType.DEVELOPER, name=ticket.resolved_by)
            self._add_edge(ticket.id, dev_id, RelType.RESOLVED_BY)

        logger.debug("Added ticket node: %s", ticket.id)

    def add_build(self, build: JenkinsBuild):
        """Add a JenkinsBuild and its related job/developer nodes."""
        # Add error node from the build failure
        error_id = f"ERR:{build.id}"
        self._add_node(
            error_id,
            NodeType.ERROR,
            source_build=build.id,
            error_log=build.error_log[:500],
            stage_failed=build.stage_failed,
            created_at=build.created_at.isoformat(),
        )

        # Add build-job node
        job_id = f"JOB:{build.job_name}"
        if job_id not in self.graph:
            self._add_node(job_id, NodeType.BUILD_JOB, name=build.job_name)
        self._add_edge(error_id, job_id, RelType.CAUSED_BY)

        # Add developer node
        if build.triggered_by:
            dev_id = f"DEV:{build.triggered_by}"
            if dev_id not in self.graph:
                self._add_node(dev_id, NodeType.DEVELOPER, name=build.triggered_by)
            self._add_edge(job_id, dev_id, RelType.TRIGGERED_BY)

        logger.debug("Added build error node: %s", error_id)
        return error_id

    def add_resolution(self, resolution: Resolution):
        """Add a Resolution node."""
        self._add_node(
            resolution.id,
            NodeType.RESOLUTION,
            description=resolution.description,
            steps=resolution.steps,
            success_rate=resolution.success_rate,
            used_count=resolution.used_count,
            error_type=resolution.error_type,
            component=resolution.component,
            created_at=resolution.created_at.isoformat(),
        )
        logger.debug("Added resolution node: %s", resolution.id)

    # -----------------------------------------------------------------------
    # Link errors to resolutions
    # -----------------------------------------------------------------------

    def link_error_to_resolution(
        self,
        error_id: str,
        resolution_id: str,
        success_rate: float,
        semantic_similarity: float = 0.0,
    ):
        """Create a RESOLVED_BY edge between an error and a resolution."""
        if error_id not in self.graph:
            logger.warning("Error node not found: %s", error_id)
            return
        if resolution_id not in self.graph:
            logger.warning("Resolution node not found: %s", resolution_id)
            return
        self._add_edge(
            error_id,
            resolution_id,
            RelType.RESOLVED_BY,
            success_rate=success_rate,
            semantic_similarity=semantic_similarity,
        )

    def store_embedding(self, node_id: str, embedding):
        """Store a precomputed embedding vector for a node."""
        self._embeddings[node_id] = embedding

    def get_embedding(self, node_id: str):
        """Retrieve the stored embedding for a node, or None."""
        return self._embeddings.get(node_id)

    # -----------------------------------------------------------------------
    # Query helpers
    # -----------------------------------------------------------------------

    def _recency_score(self, node_id: str) -> float:
        """
        Score in [0, 1] where 1 = very recent (within last 7 days)
        and 0 = older than 180 days.
        """
        ts = self._timestamps.get(node_id)
        if ts is None:
            return 0.0
        age_days = (datetime.utcnow() - ts).days
        max_age = 180.0
        return max(0.0, 1.0 - age_days / max_age)

    def get_related_resolutions(
        self, error_id: str, top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Return up to top_k resolutions related to the given error node,
        sorted descending by composite score.

        Composite score = 0.4 * semantic_similarity
                        + 0.35 * success_rate
                        + 0.25 * recency_score
        """
        if error_id not in self.graph:
            return []

        results = []
        for neighbor in self.graph.successors(error_id):
            node_data = self.graph.nodes[neighbor]
            if node_data.get("node_type") != NodeType.RESOLUTION:
                continue
            edge_data = self.graph.edges[error_id, neighbor]
            sem_sim = edge_data.get("semantic_similarity", 0.0)
            success_rate = node_data.get("success_rate", 0.0)
            recency = self._recency_score(neighbor)

            composite = (
                0.4 * sem_sim
                + 0.35 * success_rate
                + 0.25 * recency
            )
            results.append(
                {
                    "resolution_id": neighbor,
                    "description": node_data.get("description", ""),
                    "steps": node_data.get("steps", []),
                    "success_rate": success_rate,
                    "semantic_similarity": sem_sim,
                    "recency_score": recency,
                    "composite_score": composite,
                    "used_count": node_data.get("used_count", 0),
                    "error_type": node_data.get("error_type", ""),
                }
            )

        results.sort(key=lambda x: x["composite_score"], reverse=True)
        return results[:top_k]

    def find_similar_errors(self, error_text: str, top_k: int = 5) -> List[str]:
        """Return error node IDs from the graph (for external similarity search)."""
        return [
            n
            for n, d in self.graph.nodes(data=True)
            if d.get("node_type") == NodeType.ERROR
        ][:top_k]

    # -----------------------------------------------------------------------
    # Stats and neighbors
    # -----------------------------------------------------------------------

    def get_stats(self) -> Dict[str, Any]:
        """Return graph statistics."""
        node_type_counts: Dict[str, int] = {}
        for _, data in self.graph.nodes(data=True):
            nt = data.get("node_type", "UNKNOWN")
            node_type_counts[nt] = node_type_counts.get(nt, 0) + 1

        edge_rel_counts: Dict[str, int] = {}
        for _, _, data in self.graph.edges(data=True):
            rt = data.get("rel_type", "UNKNOWN")
            edge_rel_counts[rt] = edge_rel_counts.get(rt, 0) + 1

        return {
            "node_count": self.graph.number_of_nodes(),
            "edge_count": self.graph.number_of_edges(),
            "node_type_breakdown": node_type_counts,
            "edge_rel_breakdown": edge_rel_counts,
        }

    def get_neighbors(self, node_id: str) -> Dict[str, Any]:
        """
        Return all neighbors (in + out) of a node, with relationship metadata.
        """
        if node_id not in self.graph:
            return {}

        node_data = dict(self.graph.nodes[node_id])
        outgoing = []
        for succ in self.graph.successors(node_id):
            edge = self.graph.edges[node_id, succ]
            outgoing.append(
                {
                    "node_id": succ,
                    "node_type": self.graph.nodes[succ].get("node_type"),
                    "rel_type": edge.get("rel_type"),
                    "direction": "outgoing",
                    **{k: v for k, v in self.graph.nodes[succ].items()
                       if k not in ("node_type",)},
                }
            )

        incoming = []
        for pred in self.graph.predecessors(node_id):
            edge = self.graph.edges[pred, node_id]
            incoming.append(
                {
                    "node_id": pred,
                    "node_type": self.graph.nodes[pred].get("node_type"),
                    "rel_type": edge.get("rel_type"),
                    "direction": "incoming",
                    **{k: v for k, v in self.graph.nodes[pred].items()
                       if k not in ("node_type",)},
                }
            )

        return {
            "node_id": node_id,
            "node_data": node_data,
            "neighbors": outgoing + incoming,
        }

    def update_success_rate(self, resolution_id: str, was_helpful: bool):
        """Update success_rate of a resolution based on feedback."""
        if resolution_id not in self.graph:
            return False
        node = self.graph.nodes[resolution_id]
        if node.get("node_type") != NodeType.RESOLUTION:
            return False
        current_rate = node.get("success_rate", 0.5)
        used_count = node.get("used_count", 0) + 1
        # Exponential moving average
        alpha = 0.1
        new_rate = current_rate + alpha * ((1.0 if was_helpful else 0.0) - current_rate)
        self.graph.nodes[resolution_id]["success_rate"] = round(new_rate, 4)
        self.graph.nodes[resolution_id]["used_count"] = used_count
        return True

    def to_serializable(self) -> Dict[str, Any]:
        """Export graph as JSON-serializable dict (for D3.js)."""
        nodes = []
        for node_id, data in self.graph.nodes(data=True):
            node_entry = {"id": node_id, **data}
            # Ensure steps are serializable
            if "steps" in node_entry and not isinstance(node_entry["steps"], list):
                node_entry["steps"] = list(node_entry["steps"])
            nodes.append(node_entry)

        links = []
        for src, dst, data in self.graph.edges(data=True):
            links.append({"source": src, "target": dst, **data})

        return {"nodes": nodes, "links": links}
