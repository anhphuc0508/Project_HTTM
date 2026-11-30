"""Build/import the merged Long Châu, WHO and native PDF knowledge graph.

python -m knowledge_graph.import_kb --export-only
python -m knowledge_graph.import_kb --file knowledge_graph/DB_diabet.cypher

Schema constraints are installed first; all knowledge nodes, relationships and
the current graph pointer are written atomically in one transaction. Other KBs
are not deleted. RAG switches only after its separate ingestion succeeds.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from config.settings import DATABASE, make_driver
from knowledge_graph.build_kb import KB_ID, OUTPUT_PATH, build_report_path, build_knowledge_base, atomic_text
from knowledge_graph.cypher_utils import read_statements
from knowledge_graph.extract_pdf import DEFAULT_PDF

RECEIPT_PATH = Path(__file__).with_name("results") / "database_initialization.json"


def import_knowledge_base(path=OUTPUT_PATH):
    path = Path(path)
    report_path = build_report_path(path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != report["cypher_sha256"]:
        raise ValueError("Cypher does not match kb_build.json; rebuild the KB before importing.")
    statements = read_statements(path)
    constraints = [s for s in statements if "CREATE CONSTRAINT " in s]
    data = [s for s in statements if s not in constraints]
    receipt = {"initialized_from": path.name, "cypher_sha256": digest, "kb_id": KB_ID,
               "build_id": report["build_id"], "checked_at_utc": datetime.now(timezone.utc).isoformat()}
    try:
        with make_driver() as driver:
            driver.verify_connectivity()
            for statement in constraints:
                driver.execute_query(statement, database_=DATABASE)

            def write(tx):
                for statement in data:
                    tx.run(statement).consume()
                scope = {"kb_id": KB_ID, "build_id": report["build_id"]}
                nodes = tx.run("MATCH (n:DiabetesKBNode {kb_id:$kb_id,build_id:$build_id}) "
                               "RETURN count(n) AS count", **scope).single()["count"]
                edges = tx.run("MATCH (:DiabetesKBNode {kb_id:$kb_id,build_id:$build_id})"
                               "-[r]->(:DiabetesKBNode {kb_id:$kb_id,build_id:$build_id}) "
                               "RETURN count(r) AS count", **scope).single()["count"]
                if nodes != report["node_count"] or edges != report["relationship_count"]:
                    raise RuntimeError("Imported graph counts do not match the validated artifact.")
                return {"nodes": nodes, "relationships": edges}

            with driver.session(database=DATABASE) as session:
                counts = session.execute_write(write)
        receipt.update(status="imported_and_verified", statements_executed=len(statements), graph_counts=counts)
    except Exception as error:
        receipt.update(status="not_imported", error_type=type(error).__name__,
                       explanation="Neo4j import did not complete; local PDF-derived KB is available.")
        atomic_text(RECEIPT_PATH, json.dumps(receipt, indent=2) + "\n")
        raise RuntimeError(f"Neo4j import failed ({type(error).__name__}). Local KB is preserved.") from None
    atomic_text(RECEIPT_PATH, json.dumps(receipt, indent=2) + "\n")
    return receipt


def prune_inactive_builds(build_id):
    """Remove this KB's obsolete derived nodes after graph and RAG both switch."""
    with make_driver() as driver:
        with driver.session(database=DATABASE) as session:
            return session.execute_write(_prune_inactive_builds, build_id)


def _prune_inactive_builds(tx, build_id):
    # Lock the state before checking it so another importer cannot switch it
    # while obsolete builds are being removed. Other KB IDs are untouched.
    state = tx.run("MATCH (s:DiabetesKBState {kb_id:$kb_id}) "
                   "SET s.cleanup_checked_at=datetime() "
                   "RETURN s.graph_build_id AS graph, s.rag_build_id AS rag", kb_id=KB_ID).single()
    if state is None or state["graph"] != build_id or state["rag"] != build_id:
        raise RuntimeError("Refusing cleanup until graph and RAG both use the expected build")
    return tx.run("MATCH (n:DiabetesKBNode {kb_id:$kb_id}) WHERE n.build_id <> $build_id "
                  "DETACH DELETE n RETURN count(n) AS removed", kb_id=KB_ID, build_id=build_id).single()["removed"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF)
    parser.add_argument("--extractor", choices=("rules", "hybrid"), default="hybrid")
    parser.add_argument("--file", type=Path)
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args(argv)
    if args.file and args.export_only:
        parser.error("--file and --export-only cannot be used together")
    path = args.file
    if path is None:
        try:
            _, report = build_knowledge_base(args.pdf, output=args.output, extractor=args.extractor)
        except Exception as error:
            raise SystemExit(f"KB build failed ({type(error).__name__}); existing artifacts are preserved.") from None
        path = args.output
        print(f"Built KB from PDF: {report['source_count']} sources; saved {path}", flush=True)
    if args.export_only:
        return
    try:
        receipt = import_knowledge_base(path)
    except RuntimeError as error:
        raise SystemExit(str(error)) from None
    print(f"Imported and verified {receipt['graph_counts']}. Run python -m rag.ingest next.")


if __name__ == "__main__":
    main()
