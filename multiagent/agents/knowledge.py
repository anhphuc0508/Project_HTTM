"""Identify entities and reuse Neo4j graph/document retrieval with source attribution."""
import re
import math
import unicodedata
from config.settings import DATABASE, EMBED_MODEL, INDEX_NAME, KB_ID, make_driver, make_gemini
from rag.retrieval import get_sources
from multiagent.agents.base import Agent
from multiagent.contracts import AgentResult

ENTITY_QUERY = """
MATCH (state:DiabetesKBState {kb_id:$kb_id})
MATCH (n:DiabetesKBEntity {kb_id:$kb_id,build_id:state.rag_build_id})
RETURN coalesce(n.canonical_id,n.id) AS id, n.name AS name, null AS name_en,
       coalesce(n.aliases, []) AS aliases, labels(n) AS labels
"""
DEFAULT_QUESTION = "Kiến thức tổng quan về bệnh đái tháo đường và các yếu tố nguy cơ là gì?"


def normalize(text):
    text = str(text).lower().replace("đ", "d")
    return "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c))


def identify_entities(query, candidates):
    query = normalize(query)
    matches = []
    for item in candidates:
        terms = [item.get("name"), item.get("name_en"), *item.get("aliases", [])]
        for term in sorted((t for t in terms if t), key=len, reverse=True):
            alias = normalize(term)
            if len(alias) >= 3 and re.search(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", query):
                matches.append({"id": item["id"], "name": item.get("name"), "matched_term": term})
                break
    return matches[:15]


class KnowledgeRetrievalAgent(Agent):
    name = "KnowledgeRetrievalAgent"
    version = "neo4j-multisource-rag-" + EMBED_MODEL

    def __init__(self, retriever=None):
        self.retriever = retriever

    def execute(self, payload):
        if not payload["enabled"]:
            return AgentResult(status="skipped", payload={"reason": "knowledge_disabled_by_request", "entities": []})
        # Patient feature values are never appended to the external embedding query.
        query = payload.get("question") or DEFAULT_QUESTION
        if self.retriever:
            sources, candidates = self.retriever(query)
        else:
            with make_driver() as driver:
                candidates, _, _ = driver.execute_query(ENTITY_QUERY, kb_id=KB_ID, database_=DATABASE)
                sources = get_sources(driver, make_gemini(), query, top_k=5)
        evidence = []
        for index, source in enumerate(sources, 1):
            score = float(source["score"])
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("Invalid retrieval score")
            evidence.append({"citation_id": index, "source_id": source["source_id"],
                             "canonical_id": source.get("canonical_id"),
                             "source_record_id": source.get("source_record_id"),
                             "source_file": source.get("source_props", {}).get("source_file"),
                             "page_number": source.get("source_props", {}).get("page_number"),
                             "publisher": source.get("publisher", ""), "title": source.get("title", ""),
                             "url": source.get("url", ""), "urls": source.get("urls") or [],
                             "score": score, "excerpt": source["text"][:2000],
                             "graph_relations": source.get("edges", [])[:8]})
        return AgentResult(status="ok" if evidence else "degraded", evidence=evidence,
                           payload={"query": query, "entities": identify_entities(query, candidates),
                                    "evidence_count": len(evidence), "index": INDEX_NAME,
                                    "reason": None if evidence else "no_evidence_retrieved"})
