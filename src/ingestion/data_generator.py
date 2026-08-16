"""
Synthetic data generator for CI/CD failure scenarios.
Generates realistic Jira tickets and Jenkins build logs.
"""
import json
import os
import random
from datetime import datetime, timedelta
from typing import List

# ---------------------------------------------------------------------------
# Seed for reproducibility
# ---------------------------------------------------------------------------
random.seed(42)

# ---------------------------------------------------------------------------
# Error scenario templates
# ---------------------------------------------------------------------------

COMPONENTS = [
    "payment-service", "auth-service", "api-gateway", "user-service",
    "notification-service", "order-service", "inventory-service",
    "recommendation-engine", "search-service", "analytics-pipeline",
]

DEVELOPERS = [
    "alice.chen", "bob.smith", "carol.jones", "david.kumar",
    "eva.rodriguez", "frank.liu", "grace.park", "henry.wilson",
]

ERROR_SCENARIOS = [
    {
        "error_type": "OOMKilled",
        "titles": [
            "Pod OOMKilled in production — payment-service",
            "Out-of-memory error crashes auth-service pod",
            "Kubernetes OOMKilled event causing service outage",
            "JVM heap exhaustion OOMKilled notification-service",
            "OOMKilled: container exceeded memory limit",
        ],
        "descriptions": [
            "Pod was OOMKilled during peak traffic. Container exceeded 512Mi memory limit. "
            "Java heap space error observed in logs before termination. "
            "Error: java.lang.OutOfMemoryError: Java heap space",
            "Kubernetes event: OOMKilled. Container memory.limit=256Mi was exceeded. "
            "kubectl logs show 'java.lang.OutOfMemoryError: GC overhead limit exceeded'. "
            "Pod restart loop detected.",
            "Node exporter alerts triggered for OOMKilled. Error log: "
            "'FATAL: Process killed due to out-of-memory condition. RSS=610MB limit=512MB'",
        ],
        "resolutions": [
            "Increased JVM heap size via -Xmx flag and raised Kubernetes memory limit to 1Gi",
            "Added memory profiling, identified memory leak in connection pool, patched and redeployed",
            "Tuned JVM GC settings, enabled G1GC, increased pod memory request to 768Mi",
        ],
        "resolution_steps": [
            ["Check pod memory usage with kubectl top pods",
             "Review JVM heap settings in Deployment yaml",
             "Increase memory limit: kubectl set resources deployment ... --limits=memory=1Gi",
             "Set JVM flags: JAVA_OPTS=-Xmx768m -Xms256m",
             "Monitor with kubectl describe pod after restart"],
            ["Run kubectl logs <pod> --previous to capture OOM stacktrace",
             "Profile heap with jmap -heap <pid>",
             "Identify memory leak using jvisualvm or async-profiler",
             "Apply patch, bump image version, redeploy"],
        ],
    },
    {
        "error_type": "ConnectionTimeout",
        "titles": [
            "Database connection timeout in order-service",
            "Redis connection pool exhausted — auth-service",
            "Connection timeout to downstream API causes cascade failure",
            "PostgreSQL connection timeout during high-load period",
            "Service mesh connection pool timeout — inter-service calls failing",
        ],
        "descriptions": [
            "ERROR: Connection to postgres:5432 timed out after 30000ms. "
            "HikariPool-1 - Connection is not available, request timed out after 30000ms. "
            "Stack trace: com.zaxxer.hikari.pool.HikariPool$PoolInitializationException",
            "FATAL: io.lettuce.core.RedisConnectionException: Connection refused: redis:6379. "
            "Connection pool of size 10 fully exhausted. All 10 connections in use for >60s.",
            "java.net.SocketTimeoutException: Read timed out after 5000ms connecting to "
            "downstream-service:8080. Circuit breaker OPEN state triggered after 5 failures.",
        ],
        "resolutions": [
            "Increased connection pool size and added connection retry logic with exponential backoff",
            "Fixed connection leak in finally block, added connection pool monitoring",
            "Tuned TCP keepalive settings and adjusted circuit breaker thresholds",
        ],
        "resolution_steps": [
            ["Check active connections: SELECT count(*) FROM pg_stat_activity",
             "Review HikariCP config: maximumPoolSize, connectionTimeout",
             "Increase pool size in application.properties: spring.datasource.hikari.maximum-pool-size=20",
             "Add connection validation: spring.datasource.hikari.connection-test-query=SELECT 1",
             "Deploy updated config and monitor pool metrics"],
            ["Identify connection leak with heap dump analysis",
             "Audit all database calls for missing connection.close() in finally blocks",
             "Wrap DB calls in try-with-resources",
             "Add Micrometer metrics for pool usage",
             "Redeploy and verify pool utilization stays below 80%"],
        ],
    },
    {
        "error_type": "TestFailure",
        "titles": [
            "Integration tests failing — NullPointerException in UserService",
            "Flaky test causes pipeline failure in payment-service",
            "Unit tests failing after dependency upgrade",
            "Test container startup timeout in CI pipeline",
            "Assertion error in end-to-end test suite",
        ],
        "descriptions": [
            "FAILED: com.example.UserServiceTest.testCreateUser — NullPointerException at line 45. "
            "java.lang.NullPointerException: Cannot invoke method getId() on null object. "
            "Test setup failed to initialize mock repository correctly.",
            "FAILURE: integration test testPaymentProcessing timed out after 120s. "
            "Testcontainers PostgreSQL container failed to start. "
            "Error: Could not pull docker image postgres:14-alpine",
            "FAILED: 23 tests, 5 failures after upgrading mockito from 4.x to 5.x. "
            "org.mockito.exceptions.misusing.UnnecessaryStubbingException detected.",
        ],
        "resolutions": [
            "Fixed mock initialization order in @BeforeEach, added null checks",
            "Upgraded Testcontainers version and pinned Docker image digest",
            "Migrated Mockito stubs to use lenient() for optional stubs",
        ],
        "resolution_steps": [
            ["Run failing test in isolation: mvn test -Dtest=UserServiceTest",
             "Check @BeforeEach and @BeforeAll setup for proper mock initialization",
             "Add @MockBean annotations for Spring context tests",
             "Fix null dereference by adding null guard or using Optional",
             "Re-run full test suite to confirm fix"],
            ["Check Testcontainers version compatibility: docker pull postgres:14-alpine manually",
             "Increase container startup timeout: withStartupTimeout(Duration.ofSeconds(180))",
             "Pin image digest to avoid upstream changes",
             "Configure ryuk.container.timeout in testcontainers.properties",
             "Retry on CI with fresh Docker daemon"],
        ],
    },
    {
        "error_type": "DeploymentError",
        "titles": [
            "Kubernetes deployment rollout stuck — ImagePullBackOff",
            "Helm chart deployment failed — invalid values.yaml",
            "ArgoCD sync failed — resource conflict",
            "Deployment CrashLoopBackOff after config change",
            "Rolling update stuck: insufficient cluster resources",
        ],
        "descriptions": [
            "kubectl rollout status: Waiting for deployment 'api-gateway' rollout to finish. "
            "Error from server: container 'api-gateway' is waiting to start: "
            "ImagePullBackOff. Failed to pull image 'registry.company.com/api-gateway:v2.3.1': "
            "rpc error: code = Unknown, unauthorized: access to the requested resource is not authorized",
            "Helm upgrade failed: UPGRADE FAILED: rendered manifests contain a resource that "
            "already exists. Error: rendered manifests contain a resource that already exists. "
            "Unable to continue with update: ServiceAccount 'app-sa' in namespace 'prod' exists",
            "ArgoCD app 'payment-service' OutOfSync. Error: the server could not find the requested resource. "
            "CRD 'servicemonitors.monitoring.coreos.com' not found in cluster.",
        ],
        "resolutions": [
            "Rotated registry credentials secret and updated imagePullSecrets in deployment",
            "Added --force flag to Helm upgrade or deleted conflicting ServiceAccount first",
            "Installed Prometheus CRDs before deploying ServiceMonitor resources",
        ],
        "resolution_steps": [
            ["Check registry credentials: kubectl get secret regcred -o yaml",
             "Rotate registry token: docker login registry.company.com",
             "Update Kubernetes secret: kubectl create secret docker-registry regcred ...",
             "Patch deployment imagePullSecrets",
             "Trigger new rollout: kubectl rollout restart deployment/api-gateway"],
            ["Delete conflicting resource: kubectl delete serviceaccount app-sa -n prod",
             "Re-run helm upgrade: helm upgrade --install app ./chart -n prod",
             "Alternatively use helm upgrade --force to replace resources",
             "Verify with: kubectl get all -n prod"],
        ],
    },
    {
        "error_type": "ConfigMissing",
        "titles": [
            "Application startup failed — missing environment variable",
            "ConfigMap not found — service cannot start",
            "Secret key missing causing authentication failure",
            "Missing database URL config causes NullPointerException on startup",
            "Feature flag config not loaded — application in degraded mode",
        ],
        "descriptions": [
            "FATAL: Required environment variable DATABASE_URL is not set. "
            "java.lang.IllegalStateException: Required property 'spring.datasource.url' not found. "
            "Application failed to start.",
            "Error: configmaps 'app-config' not found in namespace 'production'. "
            "Pod status: Error. kubectl describe pod shows: "
            "'MountVolume.SetUp failed for volume: configmap references non-existent config map'",
            "ERROR: JWT_SECRET environment variable not configured. "
            "com.example.security.JwtTokenProvider: Cannot initialize JWT provider without secret key. "
            "All authentication endpoints returning 500 Internal Server Error.",
        ],
        "resolutions": [
            "Added missing environment variable to deployment manifest and secrets store",
            "Created missing ConfigMap from template and redeployed",
            "Rotated and re-provisioned secret via Vault, updated Kubernetes secret reference",
        ],
        "resolution_steps": [
            ["Identify missing variable: kubectl describe pod <name> | grep -A5 'Environment'",
             "Add to deployment env section or reference from Secret",
             "Create secret: kubectl create secret generic app-secret --from-literal=DATABASE_URL=...",
             "Reference in deployment: envFrom: - secretRef: name: app-secret",
             "Restart deployment: kubectl rollout restart deployment/<name>"],
            ["Check if ConfigMap exists: kubectl get configmap -n production",
             "Create ConfigMap from file: kubectl create configmap app-config --from-file=config.yaml",
             "Verify pod can mount it: kubectl describe pod after restart",
             "Update Helm values.yaml to include config and redeploy"],
        ],
    },
    {
        "error_type": "DiskPressure",
        "titles": [
            "Node DiskPressure evicting pods from analytics-pipeline",
            "Persistent volume claim full — database write failure",
            "Log rotation not configured — disk 100% used",
            "Build cache disk full causing CI failure",
            "Docker image layer cache exhausted on build node",
        ],
        "descriptions": [
            "Node condition DiskPressure=True. Kubelet evicted pod analytics-pipeline-xxx. "
            "df -h shows /var/lib/docker at 98% utilization. "
            "Error: Error writing to PersistentVolume: no space left on device",
            "ERROR: FATAL: could not write to file 'pg_wal/000000010000001C00000001': "
            "No space left on device. PostgreSQL PANIC: could not write to file in data directory.",
            "Jenkins build failed: java.io.IOException: No space left on device "
            "while writing build artifacts to /var/jenkins_home/workspace/.",
        ],
        "resolutions": [
            "Ran docker system prune, expanded EBS volume, configured log rotation",
            "Extended PVC storage class, migrated old WAL files to S3 archive",
            "Configured Jenkins workspace cleanup plugin, added disk usage alerts",
        ],
        "resolution_steps": [
            ["Check disk usage: df -h && du -sh /var/lib/docker/*",
             "Clean Docker artifacts: docker system prune -af --volumes",
             "Resize EBS volume via AWS console",
             "Extend filesystem: sudo resize2fs /dev/xvdb",
             "Configure logrotate for container logs"],
            ["Check PVC: kubectl get pvc -n production",
             "Resize PVC: kubectl patch pvc data-pvc -p '{\"spec\":{\"resources\":{\"requests\":{\"storage\":\"50Gi\"}}}}'",
             "Archive old data to S3: aws s3 sync /data/archive s3://backups/",
             "Set up automated archival cron job"],
        ],
    },
    {
        "error_type": "NetworkPolicy",
        "titles": [
            "NetworkPolicy blocking inter-service communication",
            "Service mesh mTLS handshake failure",
            "Ingress controller 502 — upstream connection refused",
            "DNS resolution failure in Kubernetes pod",
            "Load balancer health check failing after deployment",
        ],
        "descriptions": [
            "ERROR: connection refused to user-service:8080 from order-service. "
            "Kubernetes NetworkPolicy 'deny-all' blocking egress to user-service namespace. "
            "curl: (7) Failed to connect to user-service port 8080: Connection refused",
            "WARN: TLS handshake failed: x509: certificate signed by unknown authority. "
            "Istio sidecar proxy error. mTLS strict mode enabled but certificate expired. "
            "upstream connect error or disconnect/reset before headers. reset reason: connection failure",
            "nginx: upstream prematurely closed connection while reading response header from upstream. "
            "Upstream health check status: 0 of 3 pods passing. "
            "Target group deregistration in progress after deploy.",
        ],
        "resolutions": [
            "Updated NetworkPolicy to allow required egress traffic between namespaces",
            "Rotated Istio certificates and restarted istio-proxy sidecars",
            "Fixed health check endpoint and added pre-stop lifecycle hook for graceful shutdown",
        ],
        "resolution_steps": [
            ["Test connectivity: kubectl exec -it <pod> -- curl user-service:8080/health",
             "Inspect NetworkPolicy: kubectl get networkpolicy -A",
             "Add egress rule allowing traffic to user-service namespace",
             "Apply: kubectl apply -f network-policy-patch.yaml",
             "Verify with re-test after policy propagation"],
            ["Check cert expiry: istioctl proxy-config secret <pod>",
             "Rotate certs: kubectl rollout restart deployment/istiod -n istio-system",
             "Restart affected pods to pick up new certs",
             "Verify mTLS: istioctl authn tls-check <pod>.<namespace>"],
        ],
    },
]

# Module-level alias used by all generator functions
SCENARIOS = ERROR_SCENARIOS


def _random_date(days_back_max: int = 90) -> datetime:
    return datetime.utcnow() - timedelta(
        days=random.randint(0, days_back_max),
        hours=random.randint(0, 23),
        minutes=random.randint(0, 59),
    )


def generate_jira_tickets(n: int = 50) -> List[dict]:
    tickets = []
    ticket_counter = 1000

    for i in range(n):
        scenario = SCENARIOS[i % len(SCENARIOS)]
        component = random.choice(COMPONENTS)
        developer = random.choice(DEVELOPERS)
        title_template = random.choice(scenario["titles"])
        title = title_template.replace(
            title_template.split("—")[0].strip(),
            title_template.split("—")[0].strip()
        )
        # Vary the title slightly
        title = f"{title.split('—')[0].strip()} — {component}"

        description = random.choice(scenario["descriptions"])
        resolution_text = random.choice(scenario["resolutions"])
        steps = random.choice(scenario["resolution_steps"])

        ticket = {
            "id": f"CICD-{ticket_counter + i}",
            "title": title,
            "description": description,
            "labels": [scenario["error_type"], component, "ci-cd", "automated"],
            "resolution": resolution_text,
            "resolved_by": developer,
            "created_at": _random_date(90).isoformat(),
            "priority": random.choice(["CRITICAL", "HIGH", "MEDIUM", "LOW"]),
            "component": component,
            "status": "RESOLVED",
            "resolution_steps": steps,
        }
        tickets.append(ticket)

    return tickets


def generate_jenkins_builds(n: int = 50) -> List[dict]:
    builds = []

    for i in range(n):
        scenario = SCENARIOS[i % len(SCENARIOS)]
        component = random.choice(COMPONENTS)
        developer = random.choice(DEVELOPERS)
        error_log = random.choice(scenario["descriptions"])
        stage_options = ["Build", "Test", "Docker Build", "Deploy", "Integration Test", "Security Scan"]

        build = {
            "id": f"BUILD-{2000 + i}",
            "job_name": f"{component}-pipeline",
            "status": "FAILURE",
            "error_log": error_log,
            "build_url": f"https://jenkins.company.com/job/{component}-pipeline/{2000 + i}/",
            "triggered_by": developer,
            "created_at": _random_date(60).isoformat(),
            "duration_seconds": random.randint(30, 600),
            "branch": random.choice(["main", "develop", f"feature/fix-{scenario['error_type'].lower()}-{i}"]),
            "stage_failed": random.choice(stage_options),
            "error_type": scenario["error_type"],
        }
        builds.append(build)

    return builds


def generate_resolutions() -> List[dict]:
    """Generate a canonical set of resolution nodes for the graph."""
    resolutions = []
    res_counter = 1

    for scenario in SCENARIOS:
        for idx, (res_text, steps) in enumerate(
            zip(scenario["resolutions"], scenario["resolution_steps"])
        ):
            resolution = {
                "id": f"RES-{res_counter:03d}",
                "description": res_text,
                "steps": steps,
                "success_rate": round(random.uniform(0.55, 0.98), 2),
                "used_count": random.randint(1, 45),
                "error_type": scenario["error_type"],
                "component": "",
                "created_at": _random_date(180).isoformat(),
            }
            resolutions.append(resolution)
            res_counter += 1

    return resolutions



def save_synthetic_data(output_dir: str = "data"):
    """Generate and save synthetic data to JSON files."""
    os.makedirs(output_dir, exist_ok=True)

    tickets = generate_jira_tickets(50)
    builds = generate_jenkins_builds(50)
    resolutions = generate_resolutions()

    tickets_path = os.path.join(output_dir, "synthetic_jira_tickets.json")
    builds_path = os.path.join(output_dir, "synthetic_jenkins_builds.json")
    resolutions_path = os.path.join(output_dir, "synthetic_resolutions.json")

    with open(tickets_path, "w", encoding="utf-8") as f:
        json.dump(tickets, f, indent=2, default=str)

    with open(builds_path, "w", encoding="utf-8") as f:
        json.dump(builds, f, indent=2, default=str)

    with open(resolutions_path, "w", encoding="utf-8") as f:
        json.dump(resolutions, f, indent=2, default=str)

    print(f"Generated {len(tickets)} Jira tickets -> {tickets_path}")
    print(f"Generated {len(builds)} Jenkins builds -> {builds_path}")
    print(f"Generated {len(resolutions)} resolutions -> {resolutions_path}")

    return tickets_path, builds_path, resolutions_path


if __name__ == "__main__":
    save_synthetic_data()
