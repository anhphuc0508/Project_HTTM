"""Start locally with python -m uvicorn api.server:app --host 127.0.0.1 --port 8000."""
from functools import lru_cache
import json
from typing import Any, Literal
from fastapi import Depends, FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from typing import Annotated
from config.paths import DEEP_LEARNING, KNOWLEDGE_GRAPH
from config.settings import DATABASE, INDEX_NAME, PROJECT_ID, make_driver, make_gemini
from deep_learning.diabetes_model import FEATURES, SCHEMA
from multiagent import VERSION
from multiagent.coordinator import CoordinatorAgent
from rag.retrieval import get_sources, answer_question
from config.language import detect_language, translate, localize_report

app = FastAPI(title="Diabetes Multiagent API", version=VERSION,
              description="Educational prototype: model prediction, explicit technical rules and source evidence.")


class AnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    features: dict[str, Any] = Field(description="26 named BRFSS features; unknown values may be null. Validated by PatientDataAgent.")
    question: str | None = Field(default="", max_length=2000)
    knowledge_enabled: bool = Field(default=True, strict=True)
    ui_language: Literal['vi', 'en'] = 'vi'


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    features: dict[str, Any]
    ui_language: Literal['vi', 'en'] = 'vi'


class KnowledgeHistoryMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["user", "assistant"]
    content: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=16000)]


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
    # This endpoint accepts general knowledge only; it has no patient feature field.
    history: list[KnowledgeHistoryMessage] = Field(default_factory=list, max_length=6)
    ui_language: Literal['vi', 'en'] = 'vi'


@lru_cache(maxsize=1)
def get_coordinator():
    return CoordinatorAgent()


@app.get("/health")
def health():
    return {"status": "ok", "service": "diabetes_multiagent", "version": VERSION,
            "model_schema_version": SCHEMA["version"], "model_classes": 4,
            "model_available": (DEEP_LEARNING / "model/diabetes_mlp.pt").is_file(),
            "cypher_available": (KNOWLEDGE_GRAPH / "DB_diabet.cypher").is_file(),
            "capabilities": ["chat", "predict", "analyze"],
            "ui_languages": ["vi", "en"], "reply_language": "current_question",
            "external_services_checked": False}


@app.get("/config")
def client_configuration():
    return {"features": FEATURES, "feature_schema": SCHEMA["fields"], "schema_version": SCHEMA["version"],
            "classes": SCHEMA["classes"], "dataset": "BRFSS 2023 (Assignment_05)",
            "sample_patient": json.loads(
        (DEEP_LEARNING / "data/sample_patient.json").read_text(encoding="utf-8"))}


@app.post("/chat")
def chat(request: ChatRequest):
    language = detect_language(request.question, request.ui_language)
    history = [message.model_dump() for message in request.history]
    prior = next((message["content"] for message in reversed(history) if message["role"] == "user"), "")
    query = f"Câu hỏi trước: {prior[:800]}\nCâu hỏi mới: {request.question}" if prior else request.question
    try:
        with make_driver() as driver, make_gemini() as ai:
            indexes, _, _ = driver.execute_query(
                "SHOW VECTOR INDEXES YIELD name, state WHERE name=$name RETURN state",
                name=INDEX_NAME, database_=DATABASE)
            if not indexes or indexes[0]["state"] != "ONLINE":
                return JSONResponse(status_code=503, content={"status": "error", "sources": [], "response_language": language,
                    "answer": translate("Kho kiến thức chưa sẵn sàng để tra cứu. Hãy thử lại sau hoặc dùng Dự đoán nhanh.", language)})
            counts, _, _ = driver.execute_query(
                "MATCH (c:DiabetesPDFRAGChunk {project_id:$project}) RETURN count(c) AS total",
                project=PROJECT_ID, database_=DATABASE)
            if not counts or not counts[0]["total"]:
                return JSONResponse(status_code=503, content={"status": "error", "sources": [], "response_language": language,
                    "answer": translate("Kho kiến thức hiện chưa có nội dung để tra cứu.", language)})
            sources = get_sources(driver, ai, query, top_k=5)
            answer = answer_question(ai, request.question, sources, history, language=language)
        evidence = [{"publisher": source.get("publisher", ""), "title": source.get("title", ""),
                     "urls": source.get("urls") or ([source["url"]] if source.get("url") else []),
                     "text": source["text"], "score": float(source["score"]),
                     "canonical_id": source.get("canonical_id"),
                     "source_record_id": source.get("source_record_id"),
                     "source_file": source.get("source_props", {}).get("source_file"),
                     "page_number": source.get("source_props", {}).get("page_number"),
                     "edges": source.get("edges", [])} for source in sources]
        return {"status": "ok", "answer": answer, "sources": evidence, "response_language": language}
    except Exception:
        # Never expose connection strings, credentials or raw provider exceptions to the browser.
        return JSONResponse(status_code=503, content={"status": "error", "sources": [], "response_language": language,
            "answer": translate("Chưa hoàn tất tra cứu lúc này. Hãy kiểm tra kết nối Neo4j/Gemini rồi thử lại. "
                                "Bạn vẫn có thể dùng Dự đoán nhanh.", language)})


@app.post("/predict")
def predict(request: PredictRequest, coordinator: CoordinatorAgent = Depends(get_coordinator)):
    # Reuse the same validation, cached model and audit as /analyze, without external retrieval.
    report = localize_report(coordinator.run({"features": request.features, "knowledge_enabled": False}), request.ui_language)
    status_code = 422 if report["status"] == "rejected" else 503 if report["prediction"] is None else 200
    return JSONResponse(status_code=status_code, content={
        "request_id": report["request_id"], "status": "ok" if status_code == 200 else report["status"],
        "prediction": report["prediction"], "validation_errors": report["validation_errors"],
        "audit": report["audit"], "workflow_status": report["status"], "response_language": request.ui_language})


@app.post("/analyze")
def analyze(request: AnalyzeRequest, coordinator: CoordinatorAgent = Depends(get_coordinator)):
    result = localize_report(coordinator.run(request.model_dump()), detect_language(request.question, request.ui_language))
    status_code = 422 if result["status"] == "rejected" else 503 if result["status"] == "error" else 200
    return JSONResponse(status_code=status_code, content=result)
