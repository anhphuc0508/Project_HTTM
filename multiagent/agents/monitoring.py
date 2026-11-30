"""Append execution metadata only; patient features and question text are excluded."""
import json
from pathlib import Path
from threading import Lock
from config.paths import REPORTS
from multiagent.agents.base import Agent
from multiagent.contracts import AgentResult, utc_now

_AUDIT_LOCK = Lock()


class MonitoringAgent(Agent):
    name = "MonitoringAgent"

    def __init__(self, audit_path=None):
        self.audit_path = Path(audit_path) if audit_path else REPORTS / "audit/events.jsonl"

    def execute(self, payload):
        record = {"request_id": payload["request_id"], "recorded_at_utc": utc_now(),
                  "workflow_status": payload["workflow_status"],
                  "agents": [{"agent": m.agent, "status": m.status, "version": m.version,
                              "duration_ms": m.duration_ms, "error_codes": [e["code"] for e in m.errors]}
                             for m in payload["messages"]]}
        with _AUDIT_LOCK:
            self.audit_path.parent.mkdir(parents=True, exist_ok=True)
            with self.audit_path.open("a", encoding="utf-8") as output:
                output.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        return AgentResult(payload={"recorded": True, "record_id": payload["request_id"],
                                    "logged_fields": ["request_id", "workflow_status", "agent_versions", "statuses", "durations", "error_codes"],
                                    "patient_features_logged": False, "question_text_logged": False})
