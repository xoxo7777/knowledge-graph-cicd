"""
Jira ticket ingestor — loads tickets from JSON, parses into JiraTicket objects,
and extracts structured error patterns from descriptions.
"""
import json
import logging
import re
from datetime import datetime
from typing import List, Tuple

from src.graph.models import JiraTicket, Resolution

logger = logging.getLogger(__name__)

# Error pattern regexes to identify error types from free-text descriptions
_ERROR_PATTERNS = [
    (re.compile(r"OOMKilled|OutOfMemoryError|java\.lang\.OutOfMemoryError|heap\s+space", re.I), "OOMKilled"),
    (re.compile(r"Connection.*timed?\s*out|SocketTimeout|connection.*refused|pool.*exhausted", re.I), "ConnectionTimeout"),
    (re.compile(r"NullPointerException|AssertionError|test.*fail|FAILED.*test|flaky\s+test", re.I), "TestFailure"),
    (re.compile(r"ImagePullBackOff|CrashLoopBackOff|Helm.*fail|ArgoCD.*fail|rollout.*stuck", re.I), "DeploymentError"),
    (re.compile(r"environment\s+variable.*not\s+set|ConfigMap.*not\s+found|Secret.*missing|config.*missing", re.I), "ConfigMissing"),
    (re.compile(r"DiskPressure|no\s+space\s+left|disk.*full|volume.*full|storage.*exhausted", re.I), "DiskPressure"),
    (re.compile(r"NetworkPolicy|mTLS|502|connection\s+refused|DNS.*fail|health.*check.*fail", re.I), "NetworkPolicy"),
]


def extract_error_type(text: str) -> str:
    """Extract the dominant error type from a text description."""
    for pattern, error_type in _ERROR_PATTERNS:
        if pattern.search(text):
            return error_type
    return "Unknown"


def extract_error_keywords(description: str) -> List[str]:
    """Extract key error terms from the description for graph tagging."""
    keywords = []
    exception_matches = re.findall(
        r"([A-Z][a-zA-Z]+(?:Exception|Error|Failure|Timeout|Killed))", description
    )
    keywords.extend(exception_matches[:5])

    # HTTP codes
    http_codes = re.findall(r"\b(4\d{2}|5\d{2})\b", description)
    keywords.extend([f"HTTP_{c}" for c in http_codes[:3]])

    return list(dict.fromkeys(keywords))  # deduplicated, order preserved


class JiraIngestor:
    """Load and parse Jira tickets from a JSON file."""

    def __init__(self, tickets_path: str):
        self.tickets_path = tickets_path

    def load(self) -> List[JiraTicket]:
        """Load all tickets from the JSON file."""
        with open(self.tickets_path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        tickets = []
        for item in raw:
            try:
                ticket = JiraTicket.from_dict(item)
                tickets.append(ticket)
            except (KeyError, ValueError) as exc:
                logger.warning("Skipping malformed ticket %s: %s", item.get("id"), exc)

        logger.info("Loaded %d Jira tickets from %s", len(tickets), self.tickets_path)
        return tickets

    def load_with_resolutions(self) -> List[Tuple[JiraTicket, Resolution]]:
        """
        Load tickets and derive a Resolution object from each ticket's resolution field.
        Returns list of (JiraTicket, Resolution) pairs.
        """
        with open(self.tickets_path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        pairs = []
        for item in raw:
            try:
                ticket = JiraTicket.from_dict(item)

                # Build a Resolution from the ticket's resolution field
                res_id = f"RES-TICKET-{ticket.id}"
                steps = item.get("resolution_steps", [ticket.resolution])
                if isinstance(steps, str):
                    steps = [steps]

                resolution = Resolution(
                    id=res_id,
                    description=ticket.resolution,
                    steps=steps,
                    success_rate=0.75,  # default starting rate
                    used_count=1,
                    error_type=extract_error_type(ticket.description),
                    component=ticket.component,
                    created_at=ticket.created_at,
                )
                pairs.append((ticket, resolution))
            except (KeyError, ValueError) as exc:
                logger.warning("Skipping malformed ticket %s: %s", item.get("id"), exc)

        logger.info("Loaded %d (ticket, resolution) pairs", len(pairs))
        return pairs
