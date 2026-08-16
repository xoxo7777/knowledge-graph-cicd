"""
Entry point for the Knowledge Graph CI/CD Failure Resolution System.

Pipeline:
1. Generate synthetic data (Jira tickets + Jenkins builds)
2. Ingest data and build knowledge graph nodes
3. Load canonical resolutions
4. Link errors to resolutions via embedding similarity
5. Persist graph to SQLite
6. Start Flask API server
"""
import json
import logging
import os
import sys

# ---------------------------------------------------------------------------
# Logging configuration (before any imports that might log)
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Path setup so src.* imports work from project root
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from dotenv import load_dotenv
load_dotenv()

from src.ingestion.data_generator import save_synthetic_data
from src.ingestion.jira_ingestor import JiraIngestor
from src.ingestion.jenkins_ingestor import JenkinsIngestor
from src.graph.knowledge_graph import KnowledgeGraph
from src.graph.embeddings import EmbeddingService
from src.graph.models import Resolution
from src.database.db import GraphDatabase
from src.api.app import create_app

# ---------------------------------------------------------------------------
# Config (can be overridden via .env)
# ---------------------------------------------------------------------------
DATA_DIR = os.environ.get("DATA_DIR", os.path.join(PROJECT_ROOT, "data"))
DB_PATH = os.environ.get("DB_PATH", os.path.join(PROJECT_ROOT, "cicd_knowledge_graph.db"))
FLASK_HOST = os.environ.get("FLASK_HOST", "0.0.0.0")
FLASK_PORT = int(os.environ.get("FLASK_PORT", "5000"))
FLASK_DEBUG = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
TOP_K_LINKS = int(os.environ.get("TOP_K_LINKS", "3"))  # resolutions linked per error


def build_graph(tickets_path: str, builds_path: str, resolutions_path: str) -> KnowledgeGraph:
    """
    Ingest all data and build the KnowledgeGraph in memory.
    """
    kg = KnowledgeGraph()

    # -----------------------------------------------------------------------
    # 1. Load canonical resolutions
    # -----------------------------------------------------------------------
    logger.info("Loading canonical resolutions from %s …", resolutions_path)
    with open(resolutions_path, "r", encoding="utf-8") as f:
        res_raw = json.load(f)

    resolutions = [Resolution.from_dict(r) for r in res_raw]
    for res in resolutions:
        kg.add_resolution(res)
    logger.info("Added %d resolution nodes", len(resolutions))

    # -----------------------------------------------------------------------
    # 2. Ingest Jira tickets
    # -----------------------------------------------------------------------
    logger.info("Ingesting Jira tickets from %s …", tickets_path)
    jira_ingestor = JiraIngestor(tickets_path)
    ticket_pairs = jira_ingestor.load_with_resolutions()

    for ticket, derived_res in ticket_pairs:
        kg.add_ticket(ticket)
        # Add the derived resolution too (if not already present)
        if derived_res.id not in kg.graph:
            kg.add_resolution(derived_res)
            resolutions.append(derived_res)

    logger.info("Added %d ticket nodes (+ derived resolutions)", len(ticket_pairs))

    # -----------------------------------------------------------------------
    # 3. Ingest Jenkins builds (error nodes)
    # -----------------------------------------------------------------------
    logger.info("Ingesting Jenkins builds from %s …", builds_path)
    jenkins_ingestor = JenkinsIngestor(builds_path)
    failed_builds = jenkins_ingestor.load_failed()
    error_node_ids = []
    for build in failed_builds:
        error_id = kg.add_build(build)
        error_node_ids.append((error_id, build.error_log))
    logger.info("Added %d error nodes from failed builds", len(error_node_ids))

    # -----------------------------------------------------------------------
    # 4. Compute embeddings and link errors to resolutions
    # -----------------------------------------------------------------------
    logger.info("Loading embedding model (this may take a moment on first run) …")
    emb_service = EmbeddingService()

    # Build resolution candidate list for similarity search
    resolution_candidates = [
        (res.id, res.description)
        for res in resolutions
    ]

    logger.info(
        "Linking %d error nodes to resolutions via semantic similarity (top-%d each) …",
        len(error_node_ids),
        TOP_K_LINKS,
    )
    for error_id, error_text in error_node_ids:
        similar = emb_service.find_similar(
            query=error_text,
            candidates=resolution_candidates,
            top_k=TOP_K_LINKS,
        )
        for res_id, similarity_score in similar:
            # Get success_rate from the resolution node
            node = kg.graph.nodes.get(res_id, {})
            success_rate = node.get("success_rate", 0.5)
            kg.link_error_to_resolution(
                error_id=error_id,
                resolution_id=res_id,
                success_rate=success_rate,
                semantic_similarity=float(similarity_score),
            )

    logger.info("Graph built: %d nodes, %d edges", kg.graph.number_of_nodes(), kg.graph.number_of_edges())
    return kg, emb_service


def main():
    logger.info("=" * 60)
    logger.info("Knowledge Graph CI/CD Failure Resolution System")
    logger.info("=" * 60)

    # -----------------------------------------------------------------------
    # Step 1: Generate synthetic data if not already present
    # -----------------------------------------------------------------------
    tickets_path = os.path.join(DATA_DIR, "synthetic_jira_tickets.json")
    builds_path = os.path.join(DATA_DIR, "synthetic_jenkins_builds.json")
    resolutions_path = os.path.join(DATA_DIR, "synthetic_resolutions.json")

    if not (os.path.exists(tickets_path) and os.path.exists(builds_path)):
        logger.info("Generating synthetic data …")
        save_synthetic_data(DATA_DIR)
    else:
        logger.info("Synthetic data already exists — skipping generation")

    # -----------------------------------------------------------------------
    # Step 2: Build the knowledge graph
    # -----------------------------------------------------------------------
    kg, emb_service = build_graph(tickets_path, builds_path, resolutions_path)

    # -----------------------------------------------------------------------
    # Step 3: Persist to SQLite
    # -----------------------------------------------------------------------
    logger.info("Persisting graph to SQLite: %s …", DB_PATH)
    db = GraphDatabase(db_path=DB_PATH)
    db.connect()
    db.save_graph(kg.to_serializable())

    # Also persist individual tickets/builds/resolutions
    with open(tickets_path, "r", encoding="utf-8") as f:
        for t in json.load(f):
            db.save_ticket(t)
    with open(builds_path, "r", encoding="utf-8") as f:
        for b in json.load(f):
            db.save_build(b)
    with open(resolutions_path, "r", encoding="utf-8") as f:
        for r in json.load(f):
            db.save_resolution(r)

    logger.info("Persistence complete.")

    # -----------------------------------------------------------------------
    # Step 4: Print stats summary
    # -----------------------------------------------------------------------
    stats = kg.get_stats()
    logger.info("Graph statistics:")
    logger.info("  Total nodes : %d", stats["node_count"])
    logger.info("  Total edges : %d", stats["edge_count"])
    for nt, count in sorted(stats["node_type_breakdown"].items()):
        logger.info("    %s : %d", nt, count)

    # -----------------------------------------------------------------------
    # Step 5: Start Flask server
    # -----------------------------------------------------------------------
    logger.info("Starting Flask API on http://%s:%d …", FLASK_HOST, FLASK_PORT)
    logger.info("  POST /api/v1/query           — query resolutions by error description")
    logger.info("  GET  /api/v1/graph/stats     — graph statistics")
    logger.info("  GET  /api/v1/graph/neighbors/<id> — neighbors of a node")
    logger.info("  POST /api/v1/feedback        — submit resolution feedback")
    logger.info("  GET  /api/v1/visualize       — D3.js graph visualization")
    logger.info("  GET  /health                 — health check")

    app = create_app(
        knowledge_graph=kg,
        embedding_service=emb_service,
        db=db,
    )
    app.run(host=FLASK_HOST, port=FLASK_PORT, debug=FLASK_DEBUG)


if __name__ == "__main__":
    main()
