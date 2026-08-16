"""
Flask REST API for the Knowledge Graph CI/CD Failure Resolution System.
"""
import json
import logging
import os
from typing import Any, Dict

from flask import Flask, jsonify, render_template, request, Response
from jinja2 import Environment, FileSystemLoader

logger = logging.getLogger(__name__)


def create_app(knowledge_graph=None, embedding_service=None, db=None) -> Flask:
    """
    Application factory.

    Parameters
    ----------
    knowledge_graph : KnowledgeGraph | None
        Pre-built graph instance.  If None the app still starts but returns
        503 for graph-dependent routes.
    embedding_service : EmbeddingService | None
        Pre-loaded embedding service.
    db : GraphDatabase | None
        Opened database connection.
    """
    app = Flask(__name__, template_folder=None)
    app.config["JSON_SORT_KEYS"] = False

    # Attach shared services to app context
    app.knowledge_graph = knowledge_graph
    app.embedding_service = embedding_service
    app.db = db

    # Resolve path to the Jinja2 template
    _base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _template_dir = os.path.join(_base_dir, "visualization")
    _jinja_env = Environment(loader=FileSystemLoader(_template_dir), autoescape=False)

    # ------------------------------------------------------------------
    # Helper
    # ------------------------------------------------------------------

    def _require_graph():
        if app.knowledge_graph is None:
            return jsonify({"error": "Knowledge graph not initialized"}), 503
        return None

    # ------------------------------------------------------------------
    # POST /api/v1/query
    # ------------------------------------------------------------------

    @app.route("/api/v1/query", methods=["POST"])
    def query_resolutions():
        """
        Body: {"error_description": "<text>"}
        Returns top-5 resolutions ranked by composite score.
        """
        err = _require_graph()
        if err:
            return err

        body = request.get_json(force=True, silent=True) or {}
        error_description = body.get("error_description", "").strip()
        if not error_description:
            return jsonify({"error": "error_description is required"}), 400

        kg = app.knowledge_graph
        emb_service = app.embedding_service

        # Collect all resolution nodes and their stored descriptions
        resolution_candidates = [
            (n, d.get("description", ""))
            for n, d in kg.graph.nodes(data=True)
            if d.get("node_type") == "RESOLUTION"
        ]

        if not resolution_candidates:
            return jsonify({"results": [], "message": "No resolutions in graph yet"}), 200

        # Find top-5 semantically similar resolutions
        if emb_service:
            similar = emb_service.find_similar(
                query=error_description,
                candidates=resolution_candidates,
                top_k=10,
            )
        else:
            # Fallback: return resolutions ordered by success_rate
            similar = [
                (res_id, 0.5)
                for res_id, _ in resolution_candidates
            ]

        # Build result with composite scoring
        results = []
        for res_id, sem_sim in similar[:10]:
            node = kg.graph.nodes.get(res_id)
            if node is None:
                continue
            success_rate = node.get("success_rate", 0.0)
            recency = kg._recency_score(res_id)
            composite = 0.4 * sem_sim + 0.35 * success_rate + 0.25 * recency
            results.append(
                {
                    "resolution_id": res_id,
                    "description": node.get("description", ""),
                    "steps": node.get("steps", []),
                    "success_rate": round(success_rate, 4),
                    "semantic_similarity": round(float(sem_sim), 4),
                    "recency_score": round(recency, 4),
                    "composite_score": round(composite, 4),
                    "used_count": node.get("used_count", 0),
                    "error_type": node.get("error_type", ""),
                }
            )

        results.sort(key=lambda x: x["composite_score"], reverse=True)
        top_5 = results[:5]

        return jsonify(
            {
                "query": error_description,
                "results": top_5,
                "total_resolutions_searched": len(resolution_candidates),
            }
        ), 200

    # ------------------------------------------------------------------
    # GET /api/v1/graph/stats
    # ------------------------------------------------------------------

    @app.route("/api/v1/graph/stats", methods=["GET"])
    def graph_stats():
        err = _require_graph()
        if err:
            return err
        stats = app.knowledge_graph.get_stats()
        return jsonify(stats), 200

    # ------------------------------------------------------------------
    # GET /api/v1/graph/neighbors/<node_id>
    # ------------------------------------------------------------------

    @app.route("/api/v1/graph/neighbors/<path:node_id>", methods=["GET"])
    def graph_neighbors(node_id: str):
        err = _require_graph()
        if err:
            return err
        data = app.knowledge_graph.get_neighbors(node_id)
        if not data:
            return jsonify({"error": f"Node '{node_id}' not found"}), 404
        return jsonify(data), 200

    # ------------------------------------------------------------------
    # POST /api/v1/feedback
    # ------------------------------------------------------------------

    @app.route("/api/v1/feedback", methods=["POST"])
    def feedback():
        err = _require_graph()
        if err:
            return err

        body = request.get_json(force=True, silent=True) or {}
        resolution_id = body.get("resolution_id", "").strip()
        was_helpful = body.get("was_helpful")

        if not resolution_id:
            return jsonify({"error": "resolution_id is required"}), 400
        if was_helpful is None:
            return jsonify({"error": "was_helpful (bool) is required"}), 400

        was_helpful = bool(was_helpful)
        updated = app.knowledge_graph.update_success_rate(resolution_id, was_helpful)
        if not updated:
            return jsonify({"error": f"Resolution '{resolution_id}' not found"}), 404

        # Persist feedback and updated rate
        if app.db:
            app.db.record_feedback(resolution_id, was_helpful)
            node = app.knowledge_graph.graph.nodes[resolution_id]
            app.db.update_resolution_success_rate(
                resolution_id,
                node.get("success_rate", 0.5),
                node.get("used_count", 0),
            )

        updated_node = app.knowledge_graph.graph.nodes[resolution_id]
        return jsonify(
            {
                "resolution_id": resolution_id,
                "was_helpful": was_helpful,
                "new_success_rate": updated_node.get("success_rate"),
                "used_count": updated_node.get("used_count"),
            }
        ), 200

    # ------------------------------------------------------------------
    # GET /api/v1/visualize
    # ------------------------------------------------------------------

    @app.route("/api/v1/visualize", methods=["GET"])
    def visualize():
        err = _require_graph()
        if err:
            return err

        kg = app.knowledge_graph
        graph_data = kg.to_serializable()

        # Sanitize for JSON embedding in HTML
        graph_json = json.dumps(graph_data, default=str)

        try:
            template = _jinja_env.get_template("graph_template.html")
            html = template.render(graph_json=graph_json)
            return Response(html, mimetype="text/html")
        except Exception as exc:
            logger.exception("Template render error: %s", exc)
            return jsonify({"error": str(exc)}), 500

    # ------------------------------------------------------------------
    # Health check
    # ------------------------------------------------------------------

    @app.route("/health", methods=["GET"])
    def health():
        kg = app.knowledge_graph
        return jsonify(
            {
                "status": "ok",
                "graph_nodes": kg.graph.number_of_nodes() if kg else 0,
                "graph_edges": kg.graph.number_of_edges() if kg else 0,
            }
        ), 200

    return app
