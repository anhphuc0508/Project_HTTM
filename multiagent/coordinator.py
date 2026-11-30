"""Sequential orchestration with validation-first execution and explicit failures."""
from time import perf_counter
from uuid import uuid4
from multiagent import VERSION
from multiagent.contracts import AgentMessage, utc_now
from multiagent.agents.patient_data import PatientDataAgent
from multiagent.agents.prediction import DLPredictionAgent
from multiagent.agents.rules import RuleBasedAgent
from multiagent.agents.knowledge import KnowledgeRetrievalAgent
from multiagent.agents.explanation import ExplanationAgent, LIMITATIONS
from multiagent.agents.monitoring import MonitoringAgent


class CoordinatorAgent:
    name = "CoordinatorAgent"
    version = VERSION

    def __init__(self, *, data=None, prediction=None, rules=None, knowledge=None,
                 explanation=None, monitoring=None):
        self.data = data or PatientDataAgent()
        self.prediction = prediction or DLPredictionAgent()
        self.rules = rules or RuleBasedAgent()
        self.knowledge = knowledge or KnowledgeRetrievalAgent()
        self.explanation = explanation or ExplanationAgent()
        self.monitoring = monitoring or MonitoringAgent()

    def run(self, request):
        request_id, started, clock = "req_" + uuid4().hex, utc_now(), perf_counter()
        messages = []
        data = self.data.run(request_id, request if isinstance(request, dict) else {})
        messages.append(data)
        if data.status != "ok":
            for agent in (self.prediction, self.rules, self.knowledge, self.explanation):
                messages.append(agent.skipped(request_id, "input_validation_failed"))
            status, prediction, rules, knowledge = "rejected", None, {}, {}
            explanation = {"summary": "Dữ liệu đầu vào không hợp lệ; chưa chạy model hoặc truy xuất tri thức.",
                           "limitations": LIMITATIONS, "human_review_required": True}
        else:
            validated = data.payload
            dl = self.prediction.run(request_id, {"features": validated["features"]})
            messages.append(dl)
            rule = self.rules.run(request_id, {"features": validated["features"],
                                               "missing_fields": validated["missing_fields"],
                                               "prediction": dl.payload if dl.status == "ok" else None})
            messages.append(rule)
            kg = self.knowledge.run(request_id, {"question": validated["question"],
                                                "enabled": validated["knowledge_enabled"]})
            messages.append(kg)
            exp = self.explanation.run(request_id, {"prediction": dl, "rules": rule, "knowledge": kg})
            messages.append(exp)
            status = "ok" if all(m.status == "ok" for m in (dl, rule, kg, exp)) else "partial"
            if dl.status == "error" or exp.status == "error":
                status = "error"
            prediction = dl.payload if dl.status == "ok" else None
            rules, knowledge = rule.payload, {**kg.payload, "status": kg.status, "evidence": kg.evidence}
            explanation = exp.payload if exp.status == "ok" else {
                "summary": "Không tạo được phần giải thích; xem trạng thái từng agent.",
                "limitations": LIMITATIONS, "human_review_required": True}
        coordinator_message = AgentMessage(
            request_id, self.name, "ok" if status == "ok" else "error" if status in ("error", "rejected") else "degraded",
            {"workflow_status": status, "execution_order": [m.agent for m in messages]}, [], self.version,
            round((perf_counter() - clock) * 1000, 3), started)
        messages.append(coordinator_message)
        monitor = self.monitoring.run(request_id, {"request_id": request_id, "workflow_status": status,
                                                   "messages": list(messages)})
        messages.append(monitor)
        if monitor.status != "ok":
            status = "partial" if status == "ok" else status
            explanation["human_review_required"] = True
            coordinator_message.status = "degraded" if status == "partial" else coordinator_message.status
            coordinator_message.payload["workflow_status"] = status
        return {"schema_version": "1.0", "request_id": request_id, "status": status,
                "started_at_utc": started, "duration_ms": round((perf_counter() - clock) * 1000, 3),
                "prediction": prediction, "rules": rules, "knowledge": knowledge,
                "explanation": explanation, "validation_errors": data.errors,
                "agents": [m.to_dict() for m in messages],
                "audit": monitor.payload if monitor.status == "ok" else {"recorded": False, "errors": monitor.errors}}
