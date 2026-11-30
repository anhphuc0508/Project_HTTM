"""Common timing and failure handling for independently testable agents."""
from time import perf_counter
from multiagent.contracts import AgentMessage, AgentResult, utc_now


class Agent:
    name = "Agent"
    version = "1.0.0"

    def execute(self, payload):
        raise NotImplementedError

    def run(self, request_id, payload):
        started, clock = utc_now(), perf_counter()
        try:
            result = self.execute(payload)
        except Exception as error:
            # Return a typed failure without leaking credentials, raw queries or input values.
            result = AgentResult(status="error", errors=[{
                "code": "agent_execution_failed", "error_type": type(error).__name__,
                "message": f"{self.name} không hoàn tất thực thi.",
            }])
        return AgentMessage(request_id, self.name, result.status, result.payload,
                            result.evidence, self.version,
                            round((perf_counter() - clock) * 1000, 3), started, result.errors)

    def skipped(self, request_id, reason):
        return AgentMessage(request_id, self.name, "skipped", {"reason": reason}, [], self.version)
