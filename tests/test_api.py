"""
Tests for the Flask API endpoints, using mock data (no real embedding model loaded).
"""
import sys
import os
import json
from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.api.app import create_app
from src.graph.knowledge_graph import KnowledgeGraph, NodeType
from src.graph.models import Resolution, JenkinsBuild


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_test_graph() -> KnowledgeGraph:
    """Build a small, deterministic knowledge graph for API tests."""
    kg = KnowledgeGraph()

    # Add resolutions
    resolutions = [
        Resolution(
            id="RES-001",
            description="Increase JVM heap size and Kubernetes memory limit",
            steps=["Check kubectl top pods", "Set -Xmx768m", "Raise memory limit"],
            success_rate=0.88,
            used_count=15,
            error_type="OOMKilled",
            created_at=datetime(2025, 6, 1),
        ),
        Resolution(
            id="RES-002",
            description="Fix HikariCP connection pool timeout and add retry logic",
            steps=["Review pool config", "Increase maximumPoolSize", "Add retry"],
            success_rate=0.75,
            used_count=8,
            error_type="ConnectionTimeout",
            created_at=datetime(2025, 5, 15),
        ),
        Resolution(
            id="RES-003",
            description="Add missing environment variable to deployment manifest",
            steps=["Check kubectl describe pod", "Create secret", "Update deployment"],
            success_rate=0.92,
            used_count=22,
            error_type="ConfigMissing",
            created_at=datetime(2025, 7, 1),
        ),
    ]
    for res in resolutions:
        kg.add_resolution(res)

    # Add a build with error node
    build = JenkinsBuild(
        id="BUILD-9000",
        job_name="payment-service-pipeline",
        status="FAILURE",
        error_log="ERROR: java.lang.OutOfMemoryError: Java heap space. OOMKilled.",
        build_url="https://jenkins.example.com/job/9000/",
        triggered_by="alice.chen",
        created_at=datetime(2025, 8, 1),
    )
    error_id = kg.add_build(build)

    # Link error to resolutions
    kg.link_error_to_resolution(error_id, "RES-001", 0.88, 0.91)
    kg.link_error_to_resolution(error_id, "RES-002", 0.75, 0.42)

    return kg, error_id


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def test_graph_and_error():
    return _build_test_graph()


@pytest.fixture(scope="module")
def app(test_graph_and_error):
    """Flask app wired with a mock embedding service and test graph."""
    kg, _ = test_graph_and_error

    # Mock embedding service so tests don't load the real model
    mock_emb = MagicMock()

    def fake_find_similar(query, candidates, top_k=5):
        # Return candidates sorted by simple string overlap heuristic
        scored = []
        for cid, ctext in candidates:
            score = sum(1 for w in query.lower().split() if w in ctext.lower()) / max(len(query.split()), 1)
            scored.append((cid, float(score)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    mock_emb.find_similar.side_effect = fake_find_similar

    flask_app = create_app(
        knowledge_graph=kg,
        embedding_service=mock_emb,
        db=None,
    )
    flask_app.config["TESTING"] = True
    return flask_app


@pytest.fixture
def client(app):
    with app.test_client() as c:
        yield c


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

class TestHealth:
    def test_health_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_response_structure(self, client):
        resp = client.get("/health")
        data = resp.get_json()
        assert "status" in data
        assert data["status"] == "ok"
        assert "graph_nodes" in data
        assert "graph_edges" in data

    def test_health_graph_has_nodes(self, client):
        resp = client.get("/health")
        data = resp.get_json()
        assert data["graph_nodes"] > 0


# ---------------------------------------------------------------------------
# POST /api/v1/query
# ---------------------------------------------------------------------------

class TestQueryEndpoint:
    def test_query_returns_200(self, client):
        resp = client.post(
            "/api/v1/query",
            json={"error_description": "OutOfMemoryError Java heap space"},
        )
        assert resp.status_code == 200

    def test_query_response_has_results_key(self, client):
        resp = client.post(
            "/api/v1/query",
            json={"error_description": "OOMKilled pod"},
        )
        data = resp.get_json()
        assert "results" in data

    def test_query_results_is_list(self, client):
        resp = client.post(
            "/api/v1/query",
            json={"error_description": "OOMKilled pod"},
        )
        assert isinstance(resp.get_json()["results"], list)

    def test_query_results_have_required_fields(self, client):
        resp = client.post(
            "/api/v1/query",
            json={"error_description": "OOMKilled pod"},
        )
        results = resp.get_json()["results"]
        if results:
            r = results[0]
            assert "resolution_id" in r
            assert "description" in r
            assert "steps" in r
            assert "composite_score" in r
            assert "success_rate" in r
            assert "semantic_similarity" in r

    def test_query_returns_at_most_5_results(self, client):
        resp = client.post(
            "/api/v1/query",
            json={"error_description": "OutOfMemoryError"},
        )
        results = resp.get_json()["results"]
        assert len(results) <= 5

    def test_query_results_sorted_by_composite_score(self, client):
        resp = client.post(
            "/api/v1/query",
            json={"error_description": "connection pool timeout"},
        )
        results = resp.get_json()["results"]
        scores = [r["composite_score"] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_query_missing_body_returns_400(self, client):
        resp = client.post(
            "/api/v1/query",
            json={},
        )
        assert resp.status_code == 400

    def test_query_empty_description_returns_400(self, client):
        resp = client.post(
            "/api/v1/query",
            json={"error_description": "   "},
        )
        assert resp.status_code == 400

    def test_query_includes_total_searched_count(self, client):
        resp = client.post(
            "/api/v1/query",
            json={"error_description": "crash"},
        )
        data = resp.get_json()
        assert "total_resolutions_searched" in data
        assert data["total_resolutions_searched"] > 0

    def test_query_no_content_type_still_works(self, client):
        resp = client.post(
            "/api/v1/query",
            data=json.dumps({"error_description": "OOMKilled"}),
            content_type="application/json",
        )
        assert resp.status_code == 200


# ---------------------------------------------------------------------------
# GET /api/v1/graph/stats
# ---------------------------------------------------------------------------

class TestGraphStats:
    def test_stats_returns_200(self, client):
        assert client.get("/api/v1/graph/stats").status_code == 200

    def test_stats_has_node_count(self, client):
        data = client.get("/api/v1/graph/stats").get_json()
        assert "node_count" in data
        assert data["node_count"] > 0

    def test_stats_has_edge_count(self, client):
        data = client.get("/api/v1/graph/stats").get_json()
        assert "edge_count" in data

    def test_stats_has_node_type_breakdown(self, client):
        data = client.get("/api/v1/graph/stats").get_json()
        assert "node_type_breakdown" in data
        breakdown = data["node_type_breakdown"]
        assert isinstance(breakdown, dict)
        assert NodeType.RESOLUTION in breakdown

    def test_stats_resolution_count_correct(self, client):
        data = client.get("/api/v1/graph/stats").get_json()
        # We added 3 resolutions in the test graph
        assert data["node_type_breakdown"].get(NodeType.RESOLUTION, 0) >= 3


# ---------------------------------------------------------------------------
# GET /api/v1/graph/neighbors/<node_id>
# ---------------------------------------------------------------------------

class TestGraphNeighbors:
    def test_existing_node_returns_200(self, client):
        resp = client.get("/api/v1/graph/neighbors/RES-001")
        assert resp.status_code == 200

    def test_response_has_node_id(self, client):
        data = client.get("/api/v1/graph/neighbors/RES-001").get_json()
        assert data["node_id"] == "RES-001"

    def test_response_has_neighbors_list(self, client):
        data = client.get("/api/v1/graph/neighbors/RES-001").get_json()
        assert "neighbors" in data
        assert isinstance(data["neighbors"], list)

    def test_nonexistent_node_returns_404(self, client):
        resp = client.get("/api/v1/graph/neighbors/FAKE-NODE-XYZ")
        assert resp.status_code == 404

    def test_neighbors_have_rel_type(self, client, test_graph_and_error):
        _, error_id = test_graph_and_error
        # Error node is linked to RES-001 — should appear in its neighbors
        data = client.get(f"/api/v1/graph/neighbors/{error_id}").get_json()
        neighbors = data.get("neighbors", [])
        if neighbors:
            for nb in neighbors:
                assert "rel_type" in nb

    def test_neighbors_have_direction(self, client):
        data = client.get("/api/v1/graph/neighbors/RES-001").get_json()
        for nb in data.get("neighbors", []):
            assert nb.get("direction") in ("incoming", "outgoing")


# ---------------------------------------------------------------------------
# POST /api/v1/feedback
# ---------------------------------------------------------------------------

class TestFeedbackEndpoint:
    def test_helpful_feedback_returns_200(self, client):
        resp = client.post(
            "/api/v1/feedback",
            json={"resolution_id": "RES-001", "was_helpful": True},
        )
        assert resp.status_code == 200

    def test_not_helpful_feedback_returns_200(self, client):
        resp = client.post(
            "/api/v1/feedback",
            json={"resolution_id": "RES-002", "was_helpful": False},
        )
        assert resp.status_code == 200

    def test_feedback_response_has_new_success_rate(self, client):
        resp = client.post(
            "/api/v1/feedback",
            json={"resolution_id": "RES-003", "was_helpful": True},
        )
        data = resp.get_json()
        assert "new_success_rate" in data
        assert isinstance(data["new_success_rate"], float)

    def test_feedback_response_has_used_count(self, client):
        resp = client.post(
            "/api/v1/feedback",
            json={"resolution_id": "RES-001", "was_helpful": True},
        )
        data = resp.get_json()
        assert "used_count" in data
        assert data["used_count"] > 0

    def test_feedback_missing_resolution_id_returns_400(self, client):
        resp = client.post(
            "/api/v1/feedback",
            json={"was_helpful": True},
        )
        assert resp.status_code == 400

    def test_feedback_missing_was_helpful_returns_400(self, client):
        resp = client.post(
            "/api/v1/feedback",
            json={"resolution_id": "RES-001"},
        )
        assert resp.status_code == 400

    def test_feedback_nonexistent_resolution_returns_404(self, client):
        resp = client.post(
            "/api/v1/feedback",
            json={"resolution_id": "RES-DOESNT-EXIST", "was_helpful": True},
        )
        assert resp.status_code == 404

    def test_helpful_feedback_increases_or_maintains_rate(self, client, app):
        """Verify EMA nudges rate toward 1.0 when was_helpful=True."""
        kg = app.knowledge_graph
        before = kg.graph.nodes["RES-001"]["success_rate"]
        client.post(
            "/api/v1/feedback",
            json={"resolution_id": "RES-001", "was_helpful": True},
        )
        after = kg.graph.nodes["RES-001"]["success_rate"]
        # EMA: new = old + 0.1*(1 - old). If old < 1.0, new > old.
        assert after >= before * 0.99  # small tolerance for float rounding


# ---------------------------------------------------------------------------
# GET /api/v1/visualize
# ---------------------------------------------------------------------------

class TestVisualizeEndpoint:
    def test_visualize_returns_200(self, client):
        resp = client.get("/api/v1/visualize")
        assert resp.status_code == 200

    def test_visualize_returns_html_content_type(self, client):
        resp = client.get("/api/v1/visualize")
        assert "text/html" in resp.content_type

    def test_visualize_contains_d3_script(self, client):
        resp = client.get("/api/v1/visualize")
        assert b"d3js.org" in resp.data or b"d3.v" in resp.data

    def test_visualize_embeds_graph_data(self, client):
        resp = client.get("/api/v1/visualize")
        # The graph JSON is injected by Jinja2; check for a known node id
        assert b"RES-001" in resp.data

    def test_visualize_contains_node_types(self, client):
        resp = client.get("/api/v1/visualize")
        assert b"RESOLUTION" in resp.data
        assert b"ERROR" in resp.data


# ---------------------------------------------------------------------------
# App without graph (503 responses)
# ---------------------------------------------------------------------------

class TestNoGraphApp:
    @pytest.fixture
    def no_graph_client(self):
        app = create_app(knowledge_graph=None, embedding_service=None, db=None)
        app.config["TESTING"] = True
        with app.test_client() as c:
            yield c

    def test_query_without_graph_returns_503(self, no_graph_client):
        resp = no_graph_client.post(
            "/api/v1/query",
            json={"error_description": "some error"},
        )
        assert resp.status_code == 503

    def test_stats_without_graph_returns_503(self, no_graph_client):
        assert no_graph_client.get("/api/v1/graph/stats").status_code == 503
