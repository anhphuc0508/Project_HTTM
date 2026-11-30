"""Produce a source-grounded report using templates; no patient values leave locally."""
from multiagent.agents.base import Agent
from multiagent.contracts import AgentResult

LIMITATIONS = [
    "Kết quả là phân loại của model nghiên cứu, không phải chẩn đoán xác nhận.",
    "Điểm softmax của bốn nhóm chưa được hiệu chỉnh thành nguy cơ y khoa cá nhân.",
    "Dữ liệu khảo sát tại Mỹ; nhóm hiếm có ít mẫu và khó phân loại chính xác.",
    "Các luật là kiểm tra kỹ thuật chưa được chuyên gia thẩm định cho sử dụng lâm sàng.",
    "Tri thức truy xuất là bằng chứng tham khảo; khác biệt hoặc mâu thuẫn nguồn cần người có chuyên môn xem xét.",
    "Hệ thống không kê thuốc, liều dùng hoặc tự thay đổi điều trị.",
]


class ExplanationAgent(Agent):
    name = "ExplanationAgent"
    version = "grounded-template-brfss-v2"

    def execute(self, payload):
        prediction, rules, knowledge = payload["prediction"], payload["rules"], payload["knowledge"]
        if prediction.status == "ok":
            p = prediction.payload
            summary = (f"MLP gán nhãn '{p['display_name']}' (mã {p['prediction']}) với điểm softmax "
                       f"{p['model_score']:.3f}, cao nhất trong 4 nhóm. Đây là phân loại phục vụ học tập, "
                       "không phải chẩn đoán hay xác suất nguy cơ cá nhân.")
        else:
            summary = "Không có dự đoán hợp lệ vì model chưa hoàn tất thực thi."
        citations = [{"citation_id": e["citation_id"], "publisher": e["publisher"], "title": e["title"],
                      "url": e["url"], "urls": e["urls"], "excerpt": e["excerpt"],
                      "source_file": e.get("source_file"), "page_number": e.get("page_number")}
                     for e in knowledge.evidence]
        knowledge_status = "Có bằng chứng truy xuất kèm nguồn." if citations else "Chưa có bằng chứng tri thức để hỗ trợ phần tra cứu trong yêu cầu này."
        review = rules.payload.get("review_required", False) or any(
            item.status in ("error", "degraded", "skipped") for item in (prediction, rules, knowledge))
        return AgentResult(payload={"summary": summary, "prediction_summary": summary,
                                    "rule_flags": rules.payload.get("flags", []),
                                    "knowledge_status": knowledge_status, "supporting_evidence": citations,
                                    "limitations": LIMITATIONS, "human_review_required": review,
                                    "generation_method": "source_grounded_template"}, evidence=citations)
