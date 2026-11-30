"""Versioned technical review rules for the four-class BRFSS MLP."""
import hashlib
import json
from pathlib import Path
from deep_learning.diabetes_model import ROOT
from multiagent.agents.base import Agent
from multiagent.contracts import AgentResult


class RuleBasedAgent(Agent):
    name = "RuleBasedAgent"

    def __init__(self, rules_path=None):
        path = Path(rules_path) if rules_path else Path(__file__).resolve().parents[1] / "rules/rules.json"
        contents = path.read_bytes()
        self.config = json.loads(contents)
        self.version = self.config["version"] + "-" + hashlib.sha256(contents).hexdigest()[:8]
        metadata = json.loads((ROOT / "model/metadata.json").read_text(encoding="utf-8"))
        self.reference = metadata["feature_reference"]

    def execute(self, payload):
        features, prediction = payload["features"], payload.get("prediction")
        missing = payload["missing_fields"]
        flags = []
        def flag(rule, message, details=None):
            flags.append({"rule_id": rule["id"], "severity": rule["severity"], "message": message,
                          "rationale": details or {"condition": rule["condition"]}})
        for rule in self.config["rules"]:
            if not rule["enabled"]:
                continue
            identifier = rule["id"]
            if identifier == "MISSING_IMPUTATION" and missing:
                flag(rule, "Dữ liệu thiếu: số được điền bằng median tập train; câu trả lời phân loại dùng nhóm thiếu riêng.", {"fields": missing})
            elif identifier == "MANY_MISSING" and len(missing) / len(features) >= rule["fraction"]:
                flag(rule, "Thiếu từ một nửa thông tin trở lên; cần xem xét kết quả model.", {"missing_count": len(missing)})
            elif identifier == "OUTSIDE_TRAIN_RANGE":
                outside = [{"field": n, "training_min": r["min"], "training_max": r["max"]}
                           for n, r in self.reference.items() if features[n] is not None
                           and not r["min"] <= features[n] <= r["max"]]
                if outside:
                    flag(rule, "Có đầu vào nằm ngoài khoảng quan sát ở tập train.", {"fields": outside})
            elif identifier == "SMALL_CLASS_MARGIN" and prediction:
                scores = sorted((c["score"] for c in prediction["class_scores"]), reverse=True)
                if scores[0] - scores[1] <= rule["margin"]:
                    flag(rule, "Hai nhóm có điểm gần nhau; cần xem xét thủ công. Đây là kiểm tra kỹ thuật.",
                         {"score_margin": scores[0] - scores[1], "review_margin": rule["margin"]})
            elif identifier == "RARE_CLASS" and prediction and prediction["prediction"] in (1, 2):
                flag(rule, "Model chọn nhóm hiếm trong dữ liệu; độ chính xác của nhóm này còn hạn chế.")
            elif identifier == "PREGNANCY_CLASS_REVIEW" and prediction and prediction["prediction"] == 2 and features["SEX"] == 1:
                flag(rule, "Nhãn chỉ mắc khi mang thai không phù hợp với mã giới tính nam; cần xem xét model.")
            elif identifier == "RESEARCH_SCOPE":
                flag(rule, "MLP học từ khảo sát BRFSS 2023 tại Mỹ, chưa được kiểm định lâm sàng; điểm số không phải nguy cơ cá nhân.")
        return AgentResult(payload={"flags": flags, "review_required": any(f["severity"] == "review" for f in flags),
                                    "review_status": self.config["review_status"], "rules_version": self.version},
                           evidence=[{"rule_id": f["rule_id"], "rationale": f["rationale"]} for f in flags])
