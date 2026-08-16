# Knowledge Graph CI/CD Failure Resolution System

A Python system that builds a **knowledge graph** from CI/CD failure data (Jira tickets + Jenkins builds), uses **semantic embeddings** to link errors to resolutions, and exposes a **REST API** for intelligent resolution lookup.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        Knowledge Graph                                  │
│                                                                         │
│  Node Types                    Relationship Types                       │
│  ──────────                    ──────────────────                       │
│  [ERROR]       ─── RESOLVED_BY ──►  [RESOLUTION]                       │
│  [ERROR]       ─── CAUSED_BY   ──►  [BUILD_JOB]                        │
│  [TICKET]      ─── AFFECTS     ──►  [COMPONENT]                        │
│  [TICKET]      ─── RESOLVED_BY ──►  [DEVELOPER]                        │
│  [BUILD_JOB]   ─── TRIGGERED_BY──►  [DEVELOPER]                        │
│  [ERROR]       ─── SIMILAR_TO  ──►  [ERROR]                            │
│  [RESOLUTION]  ─── FIXED_IN    ──►  [COMPONENT]                        │
│                                                                         │
│  Composite Score = 0.40 × semantic_similarity                           │
│                  + 0.35 × success_rate                                  │
│                  + 0.25 × recency_score                                 │
└─────────────────────────────────────────────────────────────────────────┘

Data Flow:
  synthetic JSON  ──► Ingestors ──► KnowledgeGraph (NetworkX DiGraph)
                                         │
                             sentence-transformers
                             (all-MiniLM-L6-v2)
                                         │
                             SQLite (GraphDatabase)
                                         │
                               Flask REST API
                                         │
                               D3.js Visualization
```

## Tech Stack

| Component | Library |
|---|---|
| Graph engine | NetworkX DiGraph |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) |
| Similarity | scikit-learn / numpy dot product |
| REST API | Flask 3.x |
| Persistence | SQLite (stdlib) |
| Visualization | D3.js v7 force-directed graph |
| Testing | pytest |

## Getting Started

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the system

```bash
python main.py
```

This will:
1. Generate 50 synthetic Jira tickets + 50 Jenkins build records under `data/`
2. Build the knowledge graph (nodes + semantic similarity edges)
3. Persist everything to `cicd_knowledge_graph.db`
4. Start the Flask API at `http://localhost:5000`

### 3. Configuration (optional)

Create a `.env` file in the project root:

```
FLASK_PORT=5000
FLASK_DEBUG=false
DATA_DIR=./data
DB_PATH=./cicd_knowledge_graph.db
TOP_K_LINKS=3
```

## API Reference

### `POST /api/v1/query`
Query the graph for resolutions matching an error description.

**Request body:**
```json
{ "error_description": "java.lang.OutOfMemoryError: Java heap space OOMKilled" }
```

**Response:**
```json
{
  "query": "...",
  "results": [
    {
      "resolution_id": "RES-001",
      "description": "Increase JVM heap size and Kubernetes memory limit",
      "steps": ["Check kubectl top pods", "Set -Xmx768m", "..."],
      "composite_score": 0.8412,
      "success_rate": 0.88,
      "semantic_similarity": 0.913,
      "recency_score": 0.74,
      "used_count": 15,
      "error_type": "OOMKilled"
    }
  ],
  "total_resolutions_searched": 14
}
```

### `GET /api/v1/graph/stats`
Graph statistics.

```json
{
  "node_count": 187,
  "edge_count": 234,
  "node_type_breakdown": { "ERROR": 50, "RESOLUTION": 14, "..." : "..." },
  "edge_rel_breakdown": { "RESOLVED_BY": 150, "CAUSED_BY": 50, "..." : "..." }
}
```

### `GET /api/v1/graph/neighbors/<node_id>`
All neighbors of a node with relationship metadata.

```bash
GET /api/v1/graph/neighbors/ERR:BUILD-2000
```

### `POST /api/v1/feedback`
Submit helpfulness feedback for a resolution (updates success_rate via EMA).

```json
{ "resolution_id": "RES-001", "was_helpful": true }
```

### `GET /api/v1/visualize`
Returns an interactive D3.js force-directed graph visualization as HTML.
- Nodes colored by type (ERROR=red, RESOLUTION=green, COMPONENT=blue, DEVELOPER=purple, BUILD_JOB=orange, TICKET=yellow)
- Hover any node to see all its properties
- Click a node to highlight its neighborhood
- Type filter buttons, zoom/pan controls

### `GET /health`
Health check.

## Running Tests

```bash
# All tests (note: test_embeddings.py loads the real model ~80MB download on first run)
pytest tests/ -v

# Fast tests only (skip embedding model load)
pytest tests/test_knowledge_graph.py tests/test_api.py -v

# Embedding tests (requires internet for first model download)
pytest tests/test_embeddings.py -v
```

## Project Structure

```
knowledge-graph-cicd/
├── main.py                          # Entry point
├── requirements.txt
├── .env                             # Optional config
├── cicd_knowledge_graph.db          # SQLite (generated on first run)
├── data/
│   ├── synthetic_jira_tickets.json  # Generated by data_generator.py
│   ├── synthetic_jenkins_builds.json
│   └── synthetic_resolutions.json
├── src/
│   ├── graph/
│   │   ├── models.py               # JiraTicket, JenkinsBuild, Resolution dataclasses
│   │   ├── knowledge_graph.py      # KnowledgeGraph (NetworkX DiGraph)
│   │   └── embeddings.py          # EmbeddingService (sentence-transformers)
│   ├── ingestion/
│   │   ├── data_generator.py       # Synthetic data generation
│   │   ├── jira_ingestor.py        # Jira JSON → JiraTicket objects
│   │   └── jenkins_ingestor.py     # Jenkins JSON → JenkinsBuild objects
│   ├── api/
│   │   └── app.py                  # Flask app factory + all routes
│   ├── database/
│   │   └── db.py                   # SQLite persistence (GraphDatabase)
│   └── visualization/
│       └── graph_template.html     # D3.js force-directed graph template
└── tests/
    ├── test_knowledge_graph.py     # Graph node/edge/scoring tests
    ├── test_embeddings.py          # Embedding correctness tests
    └── test_api.py                 # Flask endpoint tests (mock embeddings)
```

## Error Types Covered

The synthetic data includes 7 CI/CD failure categories:

| Error Type | Example |
|---|---|
| `OOMKilled` | Pod killed by Kubernetes OOM, Java heap exhausted |
| `ConnectionTimeout` | HikariCP pool exhausted, Redis connection refused |
| `TestFailure` | Flaky Testcontainers tests, Mockito stub errors |
| `DeploymentError` | ImagePullBackOff, Helm upgrade failed, ArgoCD OutOfSync |
| `ConfigMissing` | Missing env var, ConfigMap not found, Secret missing |
| `DiskPressure` | Node DiskPressure, PVC full, Jenkins workspace full |
| `NetworkPolicy` | NetworkPolicy blocking traffic, mTLS cert expired, 502 errors |
