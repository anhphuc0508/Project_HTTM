"""Validate raw input before inference, retrieval or other external service calls."""
from deep_learning.diabetes_model import FEATURES, validate_features, FeatureValidationError
from multiagent.agents.base import Agent
from multiagent.contracts import AgentResult


class PatientDataAgent(Agent):
    name = "PatientDataAgent"

    def execute(self, payload):
        raw = payload.get("features")
        errors = []
        try:
            normalized, missing = validate_features(raw)
        except FeatureValidationError as error:
            return AgentResult(status="error", errors=error.errors)
        question = payload.get("question", "")
        if question is None:
            question = ""
        if not isinstance(question, str) or len(question) > 2000:
            errors.append({"code": "invalid_question", "field": "question", "message": "Câu hỏi phải là chuỗi tối đa 2000 ký tự."})
        if not isinstance(payload.get("knowledge_enabled", True), bool):
            errors.append({"code": "invalid_option", "field": "knowledge_enabled", "message": "Tùy chọn phải là boolean."})
        if errors:
            return AgentResult(status="error", errors=errors)
        return AgentResult(payload={"features": normalized, "feature_order": FEATURES,
                                    "missing_fields": missing, "question": question.strip(),
                                    "knowledge_enabled": payload.get("knowledge_enabled", True)},
                           evidence=[{"method": "strict_schema_validation", "fields": FEATURES,
                                      "preprocessing": "Reuse the saved training-only imputer and scaler"}])
