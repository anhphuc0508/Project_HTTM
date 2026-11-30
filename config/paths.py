"""Resolve all project directories independently of the terminal location."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEEP_LEARNING = ROOT / "deep_learning"
KNOWLEDGE_GRAPH = ROOT / "knowledge_graph"
RAG = ROOT / "rag"
UI = ROOT / "ui"
REPORTS = ROOT / "reports"
