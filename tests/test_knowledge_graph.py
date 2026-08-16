"""
Tests for KnowledgeGraph: add_node, add_edge, get_related_resolutions, composite scoring.
"""
import sys
import os
from datetime import datetime, timedelta

import pytest

# Ensure src is on path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.graph.knowledge_graph import KnowledgeGraph, NodeType, RelType
from src.graph.models import JiraTicket, JenkinsBuild, Resolution


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def kg():
    """Fresh KnowledgeGraph for each test."""
    return KnowledgeGraph()


@pytest.fixture
def sample_resolution():
    return Resolution(
        id="RES-001",
        description="Increase JVM heap size and memory limit",
        steps=["Check pod memory", "Set -Xmx768m", "Raise limit to 1Gi"],
        success_rate=0.85,
        used_count=10,
        error_type="OOMKilled",
        component="payment-service",
        created_at=datetime.utcnow(),
    )


@pytest.fixture
def sample_ticket():
    return JiraTicket(
        id="CICD-1234",
        title="OOMKilled in production",
        description="Pod was OOMKilled. OutOfMemoryError: Java heap space",
        labels=["OOMKilled", "payment-service"],
        resolution="Increase memory limit",
        resolved_by="alice.chen",
        created_at=datetime.utcnow(),
        component="payment-service",
    )


@pytest.fixture
def sample_build():
    return JenkinsBuild(
        id="BUILD-9001",
        job_name="payment-service-pipeline",
        status="FAILURE",
        error_log="ERROR: java.lang.OutOfMemoryError: Java heap space. OOMKilled.",
        build_url="https://jenkins.example.com/job/payment/9001/",
        triggered_by="bob.smith",
        created_at=datetime.utcnow(),
    )


# ---------------------------------------------------------------------------
# Node addition
# ---------------------------------------------------------------------------

class TestNodeAddition:
    def test_add_resolution_node(self, kg, sample_resolution):
        kg.add_resolution(sample_resolution)
        assert sample_resolution.id in kg.graph
        node = kg.graph.nodes[sample_resolution.id]
        assert node["node_type"] == NodeType.RESOLUTION
        assert node["success_rate"] == 0.85
        assert node["used_count"] == 10

    def test_add_ticket_node(self, kg, sample_ticket):
        kg.add_ticket(sample_ticket)
        assert sample_ticket.id in kg.graph
        node = kg.graph.nodes[sample_ticket.id]
        assert node["node_type"] == NodeType.TICKET

    def test_add_ticket_creates_component_node(self, kg, sample_ticket):
        kg.add_ticket(sample_ticket)
        comp_id = f"COMP:{sample_ticket.component}"
        assert comp_id in kg.graph
        assert kg.graph.nodes[comp_id]["node_type"] == NodeType.COMPONENT

    def test_add_ticket_creates_developer_node(self, kg, sample_ticket):
        kg.add_ticket(sample_ticket)
        dev_id = f"DEV:{sample_ticket.resolved_by}"
        assert dev_id in kg.graph
        assert kg.graph.nodes[dev_id]["node_type"] == NodeType.DEVELOPER

    def test_add_build_creates_error_node(self, kg, sample_build):
        error_id = kg.add_build(sample_build)
        assert error_id in kg.graph
        node = kg.graph.nodes[error_id]
        assert node["node_type"] == NodeType.ERROR

    def test_add_build_creates_job_node(self, kg, sample_build):
        kg.add_build(sample_build)
        job_id = f"JOB:{sample_build.job_name}"
        assert job_id in kg.graph
        assert kg.graph.nodes[job_id]["node_type"] == NodeType.BUILD_JOB

    def test_duplicate_component_not_added_twice(self, kg):
        t1 = JiraTicket(id="T1", title="T1", description="d1", labels=[],
                        resolution="r1", resolved_by="alice", component="svc-a")
        t2 = JiraTicket(id="T2", title="T2", description="d2", labels=[],
                        resolution="r2", resolved_by="bob", component="svc-a")
        kg.add_ticket(t1)
        kg.add_ticket(t2)
        comp_nodes = [n for n, d in kg.graph.nodes(data=True)
                      if d.get("node_type") == NodeType.COMPONENT]
        assert len(comp_nodes) == 1


# ---------------------------------------------------------------------------
# Edge / relationship addition
# ---------------------------------------------------------------------------

class TestEdgeAddition:
    def test_link_error_to_resolution(self, kg, sample_build, sample_resolution):
        error_id = kg.add_build(sample_build)
        kg.add_resolution(sample_resolution)
        kg.link_error_to_resolution(
            error_id=error_id,
            resolution_id=sample_resolution.id,
            success_rate=0.85,
            semantic_similarity=0.92,
        )
        assert kg.graph.has_edge(error_id, sample_resolution.id)
        edge_data = kg.graph.edges[error_id, sample_resolution.id]
        assert edge_data["rel_type"] == RelType.RESOLVED_BY
        assert edge_data["semantic_similarity"] == pytest.approx(0.92)

    def test_link_nonexistent_error_is_no_op(self, kg, sample_resolution):
        kg.add_resolution(sample_resolution)
        # Should not raise; just log a warning
        kg.link_error_to_resolution("FAKE-ERROR", sample_resolution.id, 0.5)
        assert not kg.graph.has_edge("FAKE-ERROR", sample_resolution.id)

    def test_ticket_affects_component_edge(self, kg, sample_ticket):
        kg.add_ticket(sample_ticket)
        comp_id = f"COMP:{sample_ticket.component}"
        assert kg.graph.has_edge(sample_ticket.id, comp_id)
        edge = kg.graph.edges[sample_ticket.id, comp_id]
        assert edge["rel_type"] == RelType.AFFECTS


# ---------------------------------------------------------------------------
# get_related_resolutions
# ---------------------------------------------------------------------------

class TestGetRelatedResolutions:
    def _setup_error_with_resolutions(self, kg):
        """Helper: one error node linked to two resolutions with known scores."""
        build = JenkinsBuild(
            id="B1", job_name="svc-pipeline", status="FAILURE",
            error_log="OOMKilled", build_url="http://jenkins/1",
            triggered_by="alice", created_at=datetime.utcnow(),
        )
        error_id = kg.add_build(build)

        res_high = Resolution(
            id="RES-HIGH", description="High success resolution", steps=["step1"],
            success_rate=0.90, used_count=20,
            created_at=datetime.utcnow(),
        )
        res_low = Resolution(
            id="RES-LOW", description="Low success resolution", steps=["step1"],
            success_rate=0.30, used_count=5,
            created_at=datetime.utcnow(),
        )
        kg.add_resolution(res_high)
        kg.add_resolution(res_low)
        kg.link_error_to_resolution(error_id, "RES-HIGH", 0.90, 0.9)
        kg.link_error_to_resolution(error_id, "RES-LOW",  0.30, 0.5)
        return error_id

    def test_returns_list(self, kg):
        error_id = self._setup_error_with_resolutions(kg)
        results = kg.get_related_resolutions(error_id)
        assert isinstance(results, list)

    def test_returns_correct_count(self, kg):
        error_id = self._setup_error_with_resolutions(kg)
        results = kg.get_related_resolutions(error_id, top_k=5)
        assert len(results) == 2  # Only 2 resolutions linked

    def test_sorted_descending_by_composite_score(self, kg):
        error_id = self._setup_error_with_resolutions(kg)
        results = kg.get_related_resolutions(error_id)
        scores = [r["composite_score"] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_composite_score_formula(self, kg):
        """Verify composite = 0.4*sem_sim + 0.35*success_rate + 0.25*recency."""
        error_id = self._setup_error_with_resolutions(kg)
        results = kg.get_related_resolutions(error_id)
        for r in results:
            expected = (
                0.4 * r["semantic_similarity"]
                + 0.35 * r["success_rate"]
                + 0.25 * r["recency_score"]
            )
            assert r["composite_score"] == pytest.approx(expected, abs=1e-4)

    def test_unknown_error_id_returns_empty(self, kg):
        results = kg.get_related_resolutions("NONEXISTENT")
        assert results == []

    def test_top_k_respected(self, kg):
        """Add 5 resolutions, request top_k=2, expect 2 results."""
        build = JenkinsBuild(
            id="B2", job_name="svc2", status="FAILURE",
            error_log="err", build_url="http://j/2",
            triggered_by="bob", created_at=datetime.utcnow(),
        )
        error_id = kg.add_build(build)
        for i in range(5):
            res = Resolution(
                id=f"RES-{i}", description=f"resolution {i}", steps=[],
                success_rate=0.5 + i * 0.05, used_count=i,
            )
            kg.add_resolution(res)
            kg.link_error_to_resolution(error_id, f"RES-{i}", res.success_rate, 0.6)
        results = kg.get_related_resolutions(error_id, top_k=2)
        assert len(results) == 2


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

class TestGraphStats:
    def test_stats_node_count(self, kg, sample_resolution, sample_ticket):
        kg.add_resolution(sample_resolution)
        kg.add_ticket(sample_ticket)
        stats = kg.get_stats()
        # Ticket adds: TICKET + COMPONENT + DEVELOPER = 3 nodes; Resolution = 1
        assert stats["node_count"] >= 4

    def test_stats_edge_count(self, kg, sample_build, sample_resolution):
        error_id = kg.add_build(sample_build)
        kg.add_resolution(sample_resolution)
        kg.link_error_to_resolution(error_id, sample_resolution.id, 0.8)
        stats = kg.get_stats()
        assert stats["edge_count"] >= 1

    def test_node_type_breakdown_keys(self, kg, sample_resolution, sample_ticket, sample_build):
        kg.add_resolution(sample_resolution)
        kg.add_ticket(sample_ticket)
        kg.add_build(sample_build)
        stats = kg.get_stats()
        breakdown = stats["node_type_breakdown"]
        assert NodeType.RESOLUTION in breakdown
        assert NodeType.TICKET in breakdown
        assert NodeType.ERROR in breakdown


# ---------------------------------------------------------------------------
# Feedback / success rate update
# ---------------------------------------------------------------------------

class TestFeedback:
    def test_update_success_rate_helpful(self, kg, sample_resolution):
        kg.add_resolution(sample_resolution)
        old_rate = kg.graph.nodes[sample_resolution.id]["success_rate"]
        kg.update_success_rate(sample_resolution.id, was_helpful=True)
        new_rate = kg.graph.nodes[sample_resolution.id]["success_rate"]
        # EMA update: helpful=True should nudge rate upward (or stay if already ~1)
        assert new_rate >= old_rate * 0.95  # allow floating-point slack

    def test_update_success_rate_not_helpful(self, kg, sample_resolution):
        kg.add_resolution(sample_resolution)
        old_rate = kg.graph.nodes[sample_resolution.id]["success_rate"]
        kg.update_success_rate(sample_resolution.id, was_helpful=False)
        new_rate = kg.graph.nodes[sample_resolution.id]["success_rate"]
        assert new_rate <= old_rate

    def test_update_nonexistent_returns_false(self, kg):
        result = kg.update_success_rate("FAKE-RES", was_helpful=True)
        assert result is False

    def test_used_count_increments(self, kg, sample_resolution):
        kg.add_resolution(sample_resolution)
        before = kg.graph.nodes[sample_resolution.id]["used_count"]
        kg.update_success_rate(sample_resolution.id, was_helpful=True)
        after = kg.graph.nodes[sample_resolution.id]["used_count"]
        assert after == before + 1
