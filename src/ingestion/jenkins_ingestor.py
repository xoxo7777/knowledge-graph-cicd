"""
Jenkins build ingestor — loads build records from JSON and parses them into
JenkinsBuild objects. Also extracts error patterns from build logs.
"""
import json
import logging
import re
from typing import List

from src.graph.models import JenkinsBuild

logger = logging.getLogger(__name__)

# Patterns to identify the primary failure reason from a build log
_LOG_PATTERNS = [
    (re.compile(r"OOMKilled|OutOfMemoryError|heap\s+space", re.I), "OOMKilled"),
    (re.compile(r"SocketTimeout|Connection.*timed?\s*out|connection.*refused", re.I), "ConnectionTimeout"),
    (re.compile(r"FAILED.*test|test.*FAILED|AssertionError|NullPointerException.*test", re.I), "TestFailure"),
    (re.compile(r"ImagePullBackOff|CrashLoopBackOff|Helm.*FAILED|ArgoCD", re.I), "DeploymentError"),
    (re.compile(r"not\s+set|not\s+found.*config|ConfigMap|env.*variable.*missing", re.I), "ConfigMissing"),
    (re.compile(r"no\s+space\s+left|DiskPressure|disk.*full", re.I), "DiskPressure"),
    (re.compile(r"NetworkPolicy|mTLS|health.*check.*fail|502", re.I), "NetworkPolicy"),
]


def classify_build_error(error_log: str) -> str:
    """Classify a build error log into a known error type."""
    for pattern, label in _LOG_PATTERNS:
        if pattern.search(error_log):
            return label
    return "Unknown"


def extract_log_summary(error_log: str, max_chars: int = 300) -> str:
    """Extract the most relevant portion of an error log."""
    # Look for lines containing ERROR, FATAL, FAILED, Exception
    important_lines = []
    for line in error_log.splitlines():
        if re.search(r"ERROR|FATAL|FAILED|Exception|Error|WARNING", line, re.I):
            important_lines.append(line.strip())
        if len(important_lines) >= 5:
            break
    summary = " | ".join(important_lines) if important_lines else error_log
    return summary[:max_chars]


class JenkinsIngestor:
    """Load and parse Jenkins build records from a JSON file."""

    def __init__(self, builds_path: str):
        self.builds_path = builds_path

    def load(self) -> List[JenkinsBuild]:
        """Load all builds from the JSON file."""
        with open(self.builds_path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        builds = []
        for item in raw:
            try:
                build = JenkinsBuild.from_dict(item)
                builds.append(build)
            except (KeyError, ValueError) as exc:
                logger.warning("Skipping malformed build %s: %s", item.get("id"), exc)

        logger.info("Loaded %d Jenkins builds from %s", len(builds), self.builds_path)
        return builds

    def load_failed(self) -> List[JenkinsBuild]:
        """Load only failed builds."""
        return [b for b in self.load() if b.status == "FAILURE"]

    def get_error_type(self, build: JenkinsBuild) -> str:
        """Classify the error type of a build."""
        return classify_build_error(build.error_log)
