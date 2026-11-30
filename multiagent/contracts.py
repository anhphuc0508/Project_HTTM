"""Messages shared by all agents; independent of HTTP and the user interface."""
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

AgentStatus = Literal["ok", "error", "skipped", "degraded"]


def utc_now():
    return datetime.now(timezone.utc).isoformat()


@dataclass
class AgentResult:
    payload: dict[str, Any] = field(default_factory=dict)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    status: AgentStatus = "ok"
    errors: list[dict[str, str]] = field(default_factory=list)


@dataclass
class AgentMessage:
    request_id: str
    agent: str
    status: AgentStatus
    payload: dict[str, Any]
    evidence: list[dict[str, Any]]
    version: str
    duration_ms: float = 0.0
    started_at_utc: str = field(default_factory=utc_now)
    errors: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)
