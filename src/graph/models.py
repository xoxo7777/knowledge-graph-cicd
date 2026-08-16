"""
Data models for the Knowledge Graph CI/CD Failure Resolution System.
"""
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional


@dataclass
class JiraTicket:
    """Represents a Jira ticket related to a CI/CD failure."""
    id: str
    title: str
    description: str
    labels: List[str]
    resolution: str
    resolved_by: str
    created_at: datetime = field(default_factory=datetime.utcnow)
    priority: str = "MEDIUM"
    component: str = ""
    status: str = "RESOLVED"

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "labels": self.labels,
            "resolution": self.resolution,
            "resolved_by": self.resolved_by,
            "created_at": self.created_at.isoformat(),
            "priority": self.priority,
            "component": self.component,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "JiraTicket":
        created_at = data.get("created_at")
        if isinstance(created_at, str):
            created_at = datetime.fromisoformat(created_at)
        elif created_at is None:
            created_at = datetime.utcnow()
        return cls(
            id=data["id"],
            title=data["title"],
            description=data["description"],
            labels=data.get("labels", []),
            resolution=data.get("resolution", ""),
            resolved_by=data.get("resolved_by", ""),
            created_at=created_at,
            priority=data.get("priority", "MEDIUM"),
            component=data.get("component", ""),
            status=data.get("status", "RESOLVED"),
        )


@dataclass
class JenkinsBuild:
    """Represents a Jenkins build with its status and error log."""
    id: str
    job_name: str
    status: str  # SUCCESS, FAILURE, UNSTABLE, ABORTED
    error_log: str
    build_url: str
    triggered_by: str
    created_at: datetime = field(default_factory=datetime.utcnow)
    duration_seconds: int = 0
    branch: str = "main"
    stage_failed: str = ""

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "job_name": self.job_name,
            "status": self.status,
            "error_log": self.error_log,
            "build_url": self.build_url,
            "triggered_by": self.triggered_by,
            "created_at": self.created_at.isoformat(),
            "duration_seconds": self.duration_seconds,
            "branch": self.branch,
            "stage_failed": self.stage_failed,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "JenkinsBuild":
        created_at = data.get("created_at")
        if isinstance(created_at, str):
            created_at = datetime.fromisoformat(created_at)
        elif created_at is None:
            created_at = datetime.utcnow()
        return cls(
            id=data["id"],
            job_name=data["job_name"],
            status=data["status"],
            error_log=data.get("error_log", ""),
            build_url=data.get("build_url", ""),
            triggered_by=data.get("triggered_by", ""),
            created_at=created_at,
            duration_seconds=data.get("duration_seconds", 0),
            branch=data.get("branch", "main"),
            stage_failed=data.get("stage_failed", ""),
        )


@dataclass
class Resolution:
    """Represents a resolution strategy for a CI/CD failure."""
    id: str
    description: str
    steps: List[str]
    success_rate: float = 0.0  # 0.0 to 1.0
    used_count: int = 0
    error_type: str = ""
    component: str = ""
    created_at: datetime = field(default_factory=datetime.utcnow)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "description": self.description,
            "steps": self.steps,
            "success_rate": self.success_rate,
            "used_count": self.used_count,
            "error_type": self.error_type,
            "component": self.component,
            "created_at": self.created_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Resolution":
        created_at = data.get("created_at")
        if isinstance(created_at, str):
            created_at = datetime.fromisoformat(created_at)
        elif created_at is None:
            created_at = datetime.utcnow()
        return cls(
            id=data["id"],
            description=data["description"],
            steps=data.get("steps", []),
            success_rate=data.get("success_rate", 0.0),
            used_count=data.get("used_count", 0),
            error_type=data.get("error_type", ""),
            component=data.get("component", ""),
            created_at=created_at,
        )
