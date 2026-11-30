"""HTTP client and presentation only; inference and retrieval run in the backend."""
import os
from datetime import datetime, timezone
from uuid import uuid4

import httpx
from config.language import detect_language, translate, class_name


class BackendUnavailable(RuntimeError):
    """The UI cannot reach a working project API."""


def api_request(method, path, payload=None, accepted_statuses=()):
    base_url = os.getenv("DIABETES_API_URL", "http://127.0.0.1:8000").rstrip("/")
    try:
        response = httpx.request(method, base_url + path, json=payload,
                                 timeout=httpx.Timeout(300, connect=5), trust_env=False)
    except httpx.RequestError as error:
        raise BackendUnavailable("Backend connection failed") from error
    if response.is_error and response.status_code not in accepted_statuses:
        response.raise_for_status()
    return response.json()


def default_profile():
    return api_request("GET", "/config")["sample_patient"]


def configuration():
    return api_request("GET", "/config")


def assistant_message(kind, content, **extra):
    return {"id": uuid4().hex, "role": "assistant", "kind": kind,
            "content": content, "created_at": datetime.now(timezone.utc).isoformat(), **extra}


def knowledge_history(messages):
    """Analysis prompts, measurements and model outputs never enter LLM history."""
    return [{"role": item["role"], "content": item["content"]}
            for item in messages if item.get("kind") == "knowledge"
            and not item.get("error") and item["role"] in ("user", "assistant")
            and isinstance(item.get("content"), str) and item["content"].strip()
            and len(item["content"]) <= 16000][-6:]


def public_sources(sources):
    """Keep evidence without embedding arrays or unrelated node properties."""
    return [{"publisher": item.get("publisher", ""), "title": item.get("title", ""),
             "urls": item.get("urls") or ([item["url"]] if item.get("url") else []),
             "text": item.get("text", item.get("excerpt", "")),
             "score": float(item.get("score", 0)),
             "canonical_id": item.get("canonical_id"), "source_record_id": item.get("source_record_id"),
             "source_file": item.get("source_file"), "page_number": item.get("page_number"),
             "edges": item.get("edges", item.get("graph_relations", []))}
            for item in sources]


def knowledge_reply(question, messages, ui_language='vi'):
    question = question.strip()
    if not question or len(question) > 2000:
        raise ValueError("Question must contain 1..2000 characters")
    result = api_request("POST", "/chat", {"question": question, "history": knowledge_history(messages), "ui_language": ui_language},
                         accepted_statuses=(503,))
    return assistant_message("knowledge", result["answer"], sources=result["sources"],
                             error=result["status"] != "ok", language=result.get('response_language', detect_language(question, ui_language)))


def analysis_reply(question, features, enabled, ui_language='vi'):
    language = detect_language(question, ui_language)
    report = api_request("POST", "/analyze", {"features": features, "question": question,
                                              "knowledge_enabled": enabled, "ui_language": ui_language}, accepted_statuses=(422, 503))
    content = report["explanation"]["summary"]
    if report["status"] == "rejected":
        content += translate("\n\nHãy kiểm tra các chỉ số ở thanh bên rồi thử lại.", language)
    elif report["status"] == "partial":
        content += translate("\n\nBáo cáo chưa đủ mọi thành phần. Bạn có thể xem chi tiết xử lý bên dưới.", language)
    return assistant_message("analysis", content, report=report,
                             sources=public_sources(report["knowledge"].get("evidence", [])), language=language)


def prediction_reply(features, language='vi'):
    result = api_request("POST", "/predict", {"features": features, "ui_language": language}, accepted_statuses=(422, 503))
    prediction = result.get("prediction")
    if not prediction:
        errors = result.get("validation_errors", [])
        content = "\n".join(f"{error.get('field', translate('Dữ liệu', language))}: {error['message']}" for error in errors)
        return assistant_message("prediction", content or translate("Chưa chạy được model. Hãy thử lại sau.", language), error=True, language=language)
    label = class_name(prediction['prediction'], language)
    if language == 'en':
        return assistant_message('prediction', f"The model assigned **{label}** to the supplied indicators. "
                                 'This is an educational classification, not a confirmed diagnosis.', prediction=prediction, language=language)
    return assistant_message(
        "prediction", f"Mô hình gán nhãn **{label}** cho bộ chỉ số đã nhập. "
        "Đây là kết quả phân loại phục vụ học tập, không phải chẩn đoán xác nhận.", prediction=prediction, language=language)


def failed_reply(kind, *, backend_unavailable=False, language='vi'):
    """Do not put exception strings or service credentials in chat transcripts."""
    if backend_unavailable:
        message = "Chưa kết nối được máy chủ xử lý. Hãy mở lại project bằng run_project.ps1 rồi thử lại."
    elif kind == "knowledge":
        message = "Mình chưa hoàn tất tra cứu lúc này. Hãy kiểm tra kết nối mạng và cấu hình "
        message += "Neo4j/Gemini, rồi gửi lại câu hỏi. Bạn vẫn có thể dùng Dự đoán nhanh."
    else:
        message = "Mình chưa xử lý được yêu cầu này. Hãy kiểm tra dữ liệu ở thanh bên rồi thử lại."
    return assistant_message(kind, translate(message, language), error=True, language=language)
