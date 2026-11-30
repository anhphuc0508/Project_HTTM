"""Build three independent source Cyphers, then merge their graph data.

python -m knowledge_graph.build_kb --deploy
python -m knowledge_graph.build_kb --merge-only --deploy
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import tempfile
from config.settings import KB_ID
from knowledge_graph.extract_pdf import DEFAULT_PDF
from knowledge_graph.extract_knowledge import extract_graph

HERE = Path(__file__).resolve().parent
REPORT_PATH = HERE / "results/kb_build.json"
OUTPUT_PATH = HERE / "DB_diabet.cypher"
PIPELINE_VERSION = "three-source-v1"


def stable_id(prefix, value):
    return prefix + ":" + hashlib.sha256(value.encode("utf-8")).hexdigest()[:24]


def cypher_literal(value):
    if isinstance(value, dict):
        return "{" + ", ".join("`" + key.replace("`", "``") + "`: " + cypher_literal(item)
                                for key, item in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(cypher_literal(item) for item in value) + "]"
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         dir=path.parent, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(text)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class GraphBuilder:
    def __init__(self):
        self.nodes = {}
        self.relations = {}

    def node(self, identifier, label, **properties):
        previous = self.nodes.get(identifier)
        if previous is None:
            self.nodes[identifier] = {"id": identifier, "label": label, "properties": properties}
        else:
            if previous["label"] != label:
                raise ValueError("Conflicting node kinds")
            if label != "DiabetesKBEntity" and previous["properties"] != properties:
                raise ValueError("Conflicting versions of the same source or passage")
            if label == "DiabetesKBEntity":
                if "kind" in properties and previous["properties"].get("kind") != properties["kind"]:
                    raise ValueError("Conflicting entity types")
                if "name" in properties:
                    previous["properties"]["name"] = min(previous["properties"]["name"], properties["name"])
            for key in ("aliases", "publishers"):
                if key in properties:
                    previous["properties"][key] = sorted(set(previous["properties"].get(key, []) + properties[key]))

    def edge(self, start, relation, finish, **properties):
        if not re.fullmatch(r"[A-Z][A-Z_]*", relation):
            raise ValueError("Invalid relation type")
        identity = json.dumps([start, relation, finish, properties], ensure_ascii=False, sort_keys=True)
        identifier = stable_id("edge", identity)
        self.relations[identifier] = {"id": identifier, "start": start, "type": relation,
                                      "end": finish, "properties": properties}


def build_report_path(output=OUTPUT_PATH):
    """Keep the import receipt beside an alternate Cypher output."""
    output = Path(output).resolve()
    if output == OUTPUT_PATH.resolve():
        return REPORT_PATH
    return output.with_suffix(".build.json")


def seal_graph(builder, *, source_kind, input_fingerprints, pdf_sha256="", pipeline=PIPELINE_VERSION):
    fingerprints = sorted(set(input_fingerprints))
    content = {"kb_id": KB_ID, "pipeline": pipeline, "source_kind": source_kind,
               "input_fingerprints": fingerprints,
               "input_sha256": hashlib.sha256("\n".join(fingerprints).encode()).hexdigest(),
               "pdf_sha256": pdf_sha256,
               "nodes": sorted(builder.nodes.values(), key=lambda n: n["id"]),
               "relations": sorted(builder.relations.values(), key=lambda r: r["id"])}
    build_id = hashlib.sha256(json.dumps(content, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:24]
    graph = {**content, "build_id": build_id}
    validate_graph(graph, {n["properties"]["url"] for n in graph["nodes"] if n["label"] == "DiabetesKBSource"})
    return graph


def graph_report(graph):
    sources = [n["properties"] for n in graph["nodes"] if n["label"] == "DiabetesKBSource"]
    pdf_sources = [s for s in sources if s["source_kind"] == "pdf"]
    pdf_inputs = [n["properties"] for n in graph["nodes"] if n["label"] == "DiabetesKBInput" and "image_policy" in n["properties"]]
    passages = [n["properties"] for n in graph["nodes"] if n["label"] == "DiabetesKBPassage"]
    return {"status": "built_and_validated", "kb_id": KB_ID, "build_id": graph["build_id"],
            "pipeline": graph["pipeline"], "source_kind": graph["source_kind"],
            "source_count": len(sources), "source_kinds": sorted({s.get("provider", s["source_kind"]) for s in sources}),
            "source_urls": sorted(s["url"] for s in sources),
            "input_sha256": graph["input_sha256"], "pdf_sha256": graph["pdf_sha256"],
            "node_count": len(graph["nodes"]), "relationship_count": len(graph["relations"]),
            "passage_count": len(passages),
            "entity_count": sum(n["label"] == "DiabetesKBEntity" for n in graph["nodes"]),
            "semantic_relation_count": sum(bool(r["properties"].get("passage_id")) for r in graph["relations"]),
            "publisher": sources[0]["publisher"] if len(sources) == 1 else None,
            "title": sources[0]["title"] if len(sources) == 1 else None,
            "pdf_file": pdf_sources[0]["source_file"] if len(pdf_sources) == 1 else None,
            "page_count": sum(i["pages"] for i in pdf_inputs),
            "pages_processed": sorted({p["page_number"] for p in passages if p.get("page_number")}),
            "pages_without_body_text": sorted({p for i in pdf_inputs for p in i["pages_without_body_text"]}),
            "image_policy": "ignored_no_ocr",
            "limitations": ["Images and OCR are excluded.", "Automatically extracted relations require human review."]}


def write_graph(graph, output, *, report=False):
    output = Path(output)
    if output.suffix.lower() != ".cypher":
        raise ValueError("Graph output must be a .cypher file")
    metadata = {k: v for k, v in graph.items() if k not in {"nodes", "relations"}}
    cypher = ("// kg-metadata " + json.dumps({"format": "diabetes-kg-v1", **metadata}, ensure_ascii=False, sort_keys=True)
              + "\n// Generated source graph; evidence remains attributed and unreviewed.\n\n"
              + ";\n\n".join(graph_statements(graph)) + ";\n")
    result = graph_report(graph)
    result.update(cypher_sha256=hashlib.sha256(cypher.encode("utf-8")).hexdigest(),
                  built_at_utc=datetime.now(timezone.utc).isoformat())
    atomic_text(output, cypher)
    if report:
        atomic_text(build_report_path(output), json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def build_documents(documents, *, source_kind, extractor="hybrid", refresh_extraction=False):
    if not documents or extractor not in {"rules", "hybrid"}:
        raise ValueError("Supply source documents and choose rules/hybrid")
    g, passages, articles = GraphBuilder(), [], []
    for doc in documents:
        source, source_id = doc["properties"], doc["id"]
        g.node(doc["input_id"], "DiabetesKBInput", **doc["input_properties"])
        g.node(source_id, "DiabetesKBSource", **source)
        g.edge(source_id, "SELECTED_BY", doc["input_id"])
        paragraphs = []
        for part in doc["passages"]:
            identifier = part["id"]
            props = {k: v for k, v in part.items() if k != "id"}
            props.update(title=source["title"], publisher=source["publisher"], url=source["url"],
                         source_document_id=source_id, review_status="unreviewed")
            if source["source_kind"] == "pdf":
                props.update(source_file=source["source_file"], pdf_sha256=source["pdf_sha256"])
            g.node(identifier, "DiabetesKBPassage", **props)
            g.edge(source_id, "HAS_PASSAGE", identifier)
            passages.append({"id": identifier, **props})
            paragraphs.append({"id": identifier, "text": props["text"], "section": props["section"]})
        articles.append({"id": source_id, "url": source["url"], "title": source["title"], "paragraphs": paragraphs})
    baseline = extract_graph(articles, topic_url="")
    for entity in baseline["entities"]:
        identifier = "entity:" + entity["id"]
        g.node(identifier, "DiabetesKBEntity", name=entity["name"], kind=entity["kind"], canonical_id=identifier,
               aliases=sorted(set([entity["name"], *entity["aliases"]])), publishers=[])
    for mention in baseline["mentions"]:
        passage = g.nodes[mention["paragraph_id"]]["properties"]
        g.node("entity:" + mention["entity_id"], "DiabetesKBEntity", publishers=[passage["publisher"]])
        g.edge(mention["paragraph_id"], "MENTIONS", "entity:" + mention["entity_id"],
               evidence=mention["evidence"], source_url=passage["url"], publisher=passage["publisher"], extractor="rules")
    for relation in baseline["triples"]:
        passage = g.nodes[relation["paragraph_id"]]["properties"]
        g.edge("entity:" + relation["subject"], relation["predicate"], "entity:" + relation["object"],
               source_url=passage["url"], passage_id=relation["paragraph_id"], publisher=passage["publisher"],
               page_number=passage.get("page_number", 0), evidence=relation["evidence"],
               evidence_kind=passage["evidence_kind"], extractor="rules", rule_id=relation["rule_id"],
               polarity="affirmed", certainty=relation["certainty"], condition=relation["condition"], review_status="unreviewed")
    extraction = None
    if extractor == "hybrid":
        from knowledge_graph.extract_gemini import apply_to_graph
        extraction = apply_to_graph(g, passages, refresh=refresh_extraction)
    pdf_shas = [d["properties"]["pdf_sha256"] for d in documents if d["properties"]["source_kind"] == "pdf"]
    graph = seal_graph(g, source_kind=source_kind,
                       input_fingerprints=[d["input_properties"]["sha256"] for d in documents],
                       pdf_sha256=pdf_shas[0] if len(pdf_shas) == 1 else "", pipeline=PIPELINE_VERSION + "-" + source_kind + "-" + extractor)
    report = graph_report(graph)
    report["gemini_extraction"] = extraction
    return graph, report


def build_knowledge_base(pdf_path=DEFAULT_PDF, *, output=OUTPUT_PATH, persist=True,
                         extractor="hybrid", refresh=False, refresh_extraction=False, merge_only=False):
    from knowledge_graph.extract_pdf import build_pdf_graph
    from knowledge_graph.extract_longchau import build_longchau_graph
    from knowledge_graph.extract_who import build_who_graph
    from knowledge_graph.merge_kb import merge_graphs, merge_cypher_files, DEFAULT_INPUTS
    output = Path(output)
    if not persist:
        graphs = [build_longchau_graph(extractor=extractor, refresh=refresh, refresh_extraction=refresh_extraction, persist=False)[0],
                  build_who_graph(extractor=extractor, refresh=refresh, refresh_extraction=refresh_extraction, persist=False)[0],
                  build_pdf_graph(pdf_path, extractor=extractor, refresh_extraction=refresh_extraction, persist=False)[0]]
        graph = merge_graphs(graphs)
        return graph, graph_report(graph)
    if not merge_only:
        build_longchau_graph(extractor=extractor, refresh=refresh, refresh_extraction=refresh_extraction)
        build_who_graph(extractor=extractor, refresh=refresh, refresh_extraction=refresh_extraction)
        build_pdf_graph(pdf_path, extractor=extractor, refresh_extraction=refresh_extraction)
    return merge_cypher_files(DEFAULT_INPUTS, output=output)


def validate_graph(graph, allowed_urls=None):
    by_id = {row["id"]: row for row in graph["nodes"]}
    if len(by_id) != len(graph["nodes"]) or not by_id:
        raise ValueError("Empty graph or duplicate node IDs")
    if len({row["id"] for row in graph["relations"]}) != len(graph["relations"]):
        raise ValueError("Duplicate relation IDs")
    for node in graph["nodes"]:
        if node["label"] != "DiabetesKBPassage":
            continue
        props = node["properties"]
        source = by_id.get(props["source_document_id"])
        if not props["text"].strip() or source is None or source["label"] != "DiabetesKBSource":
            raise ValueError("Passage has no text or source document")
        source = source["properties"]
        page, start, end = props.get("page_number"), props.get("char_start"), props.get("char_end")
        if props["url"] != source["url"]:
            raise ValueError("Passage source mismatch")
        if source["source_kind"] == "pdf":
            if (props.get("source_file") != source["source_file"] or props.get("pdf_sha256") != source["pdf_sha256"]):
                raise ValueError("Passage source mismatch")
            if type(page) is not int or not 1 <= page <= len(source["page_texts"]):
                raise ValueError("Passage does not match its exact PDF page and offsets")
            original = source["page_texts"][page - 1]
        elif source["source_kind"] == "web":
            original = source["text"]
        else:
            raise ValueError("Unsupported document source kind")
        if (type(start) is not int or type(end) is not int or not 0 <= start < end <= len(original)
                or original[start:end] != props["text"]):
            raise ValueError("Passage does not match its exact PDF page and offsets")
    for row in graph["relations"]:
        if row["start"] not in by_id or row["end"] not in by_id:
            raise ValueError("Dangling relation")
        props = row["properties"]
        if allowed_urls is not None and props.get("source_url") is not None and props["source_url"] not in allowed_urls:
            raise ValueError("Relation source was not selected by the PDF")
        passage_id = props.get("passage_id")
        if row["type"] == "MENTIONS":
            passage_id = row["start"]
        if passage_id:
            passage = by_id.get(passage_id)
            if passage is None or passage["label"] != "DiabetesKBPassage":
                raise ValueError("Relation has no supporting passage")
            passage = passage["properties"]
            if (props.get("source_url") != passage["url"] or not props.get("evidence", "").strip()
                    or props["evidence"] not in passage["text"]):
                raise ValueError("Relation evidence is not an exact source quote")
            if row["type"] != "MENTIONS" and props.get("page_number", 0) != passage.get("page_number", 0):
                raise ValueError("Relation page mismatch")
    if not any(n["label"] == "DiabetesKBPassage" for n in graph["nodes"]):
        raise ValueError("Graph has no knowledge text")


def graph_statements(graph):
    statements = [
        "CREATE CONSTRAINT diabetes_pdf_node_key IF NOT EXISTS FOR (n:DiabetesKBNode) REQUIRE (n.kb_id, n.build_id, n.id) IS UNIQUE",
        "CREATE CONSTRAINT diabetes_pdf_state_key IF NOT EXISTS FOR (n:DiabetesKBState) REQUIRE n.kb_id IS UNIQUE",
    ]
    scope = "kb_id:" + cypher_literal(KB_ID) + ", build_id:" + cypher_literal(graph["build_id"])
    grouped = defaultdict(list)
    for row in graph["nodes"]:
        grouped[row["label"]].append({"id": row["id"], "props": row["properties"]})
    for label, rows in sorted(grouped.items()):
        if not re.fullmatch(r"[A-Za-z][A-Za-z_]*", label):
            raise ValueError("Invalid label")
        statements.append("UNWIND " + cypher_literal(rows) + " AS row MERGE (n:DiabetesKBNode:" + label
                          + " {" + scope + ", id:row.id}) SET n += row.props")
    grouped = defaultdict(list)
    for row in graph["relations"]:
        grouped[row["type"]].append(row)
    for relation, rows in sorted(grouped.items()):
        if not re.fullmatch(r"[A-Z][A-Z_]*", relation):
            raise ValueError("Invalid relationship type")
        statements.append("UNWIND " + cypher_literal(rows) + " AS row "
                          "MATCH (a:DiabetesKBNode {" + scope + ", id:row.start}), "
                          "(b:DiabetesKBNode {" + scope + ", id:row.end}) "
                          "MERGE (a)-[r:" + relation + " {" + scope + ", id:row.id}]->(b) SET r += row.properties")
    statements.append("MERGE (s:DiabetesKBState {kb_id:" + cypher_literal(KB_ID) + "}) "
                      "SET s.graph_build_id=" + cypher_literal(graph["build_id"])
                      + ", s.pdf_sha256=" + cypher_literal(graph["pdf_sha256"])
                      + ", s.input_sha256=" + cypher_literal(graph["input_sha256"]))
    return statements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF)
    parser.add_argument("--extractor", choices=("rules", "hybrid"), default="hybrid")
    parser.add_argument("--refresh", action="store_true", help="Download website HTML again")
    parser.add_argument("--refresh-extraction", action="store_true")
    parser.add_argument("--merge-only", action="store_true", help="Read the existing three source Cyphers without extracting again")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--deploy", action="store_true")
    args = parser.parse_args()
    if args.deploy and args.output.resolve() != OUTPUT_PATH.resolve():
        parser.error("Use the default --output when deploying the active KB")
    try:
        _, report = build_knowledge_base(args.pdf, output=args.output, extractor=args.extractor,
            refresh=args.refresh, refresh_extraction=args.refresh_extraction, merge_only=args.merge_only)
    except Exception as error:
        raise SystemExit(f"Build failed ({type(error).__name__}); existing final Cypher is preserved. "
                         "Check the selected URLs, source files and Gemini quota.") from None
    print(f"Merged {report['source_count']} documents into {report['entity_count']} entities and "
          f"{report['relationship_count']} relationships: {args.output.resolve()}", flush=True)
    if args.deploy:
        from knowledge_graph.import_kb import import_knowledge_base, prune_inactive_builds
        from rag.ingest import main as ingest_rag
        import_knowledge_base(args.output)
        ingest_rag()
        print(f"Removed {prune_inactive_builds(report['build_id'])} obsolete nodes.", flush=True)


if __name__ == "__main__":
    main()
