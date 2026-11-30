"""Shared connection settings and Neo4j helpers for the Diabetes GraphRAG demo."""
import os
from pathlib import Path
from dotenv import load_dotenv
from neo4j import GraphDatabase
from openai import OpenAI

ENV_PATH = Path(__file__).with_name(".env")
load_dotenv(ENV_PATH)
DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")
EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.1-flash-lite")
EXTRACTION_MODEL = os.getenv("GEMINI_EXTRACTION_MODEL", "gemini-3.1-flash-lite")
EMBED_DIMENSIONS = 1536
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
KB_ID = "diabetes_pdf_v1"
INDEX_NAME = "diabetes_pdf_vector_v1"
RAG_LABEL = "DiabetesPDFRAGChunk"
PROJECT_ID = "diabetes_pdf_v1"


def check_settings(needed):
    missing = [k for k in needed if os.getenv(k, "").strip() in ("", "REPLACE_ME")]
    if missing:
        raise RuntimeError(f"Thiếu cấu hình trong {ENV_PATH}: {', '.join(missing)}")


def make_driver():
    check_settings(("NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD"))
    return GraphDatabase.driver(
        os.environ["NEO4J_URI"],
        auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]),
        connection_timeout=10, connection_acquisition_timeout=15,
        max_transaction_retry_time=15,
    )


def make_gemini():
    check_settings(("GEMINI_API_KEY",))
    return OpenAI(
        api_key=os.environ["GEMINI_API_KEY"],
        base_url=GEMINI_BASE_URL,
        timeout=60,
        max_retries=0,
    )

