"""Read three source Cyphers, consolidate their graph data, export one Cypher.

python -m knowledge_graph.merge_kb
No scraping, Gemini calls, database calls or sidecar graph JSON are used here.
"""
import argparse
from pathlib import Path

from knowledge_graph.build_kb import GraphBuilder, OUTPUT_PATH, seal_graph, write_graph
from knowledge_graph.cypher_utils import read_graph

HERE = Path(__file__).resolve().parent
DEFAULT_INPUTS = tuple(HERE / "results" / f"{name}.cypher" for name in ("longchau", "who", "pdf"))


def merge_graphs(graphs):
    if len(graphs) != 3 or {g["source_kind"] for g in graphs} != {"longchau", "who", "pdf"}:
        raise ValueError("Supply exactly one Long Châu graph, one WHO graph and one PDF graph")
    builder = GraphBuilder()
    fingerprints, pdf_sha256 = [], ""
    for graph in sorted(graphs, key=lambda g: g["source_kind"]):
        fingerprints.extend(graph["input_fingerprints"])
        if graph["source_kind"] == "pdf":
            pdf_sha256 = graph["pdf_sha256"]
        for node in graph["nodes"]:
            builder.node(node["id"], node["label"], **node["properties"])
        for edge in graph["relations"]:
            builder.edge(edge["start"], edge["type"], edge["end"], **edge["properties"])
    return seal_graph(builder, source_kind="merged", input_fingerprints=fingerprints,
                      pdf_sha256=pdf_sha256, pipeline="three-source-merged-v1")


def merge_cypher_files(inputs=DEFAULT_INPUTS, *, output=OUTPUT_PATH):
    inputs, output = [Path(p).resolve() for p in inputs], Path(output).resolve()
    if output in inputs or len(set(inputs)) != 3:
        raise ValueError("Three distinct input files and a separate output are required")
    graph = merge_graphs([read_graph(path) for path in inputs])
    report = write_graph(graph, output, report=True)
    return graph, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--longchau", type=Path, default=DEFAULT_INPUTS[0])
    parser.add_argument("--who", type=Path, default=DEFAULT_INPUTS[1])
    parser.add_argument("--pdf", type=Path, default=DEFAULT_INPUTS[2])
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    try:
        _, report = merge_cypher_files((args.longchau, args.who, args.pdf), output=args.output)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(f"Merge failed: {error}") from None
    print(f"Merged {report['source_count']} documents, {report['entity_count']} entities, "
          f"{report['relationship_count']} relationships -> {args.output.resolve()}")


if __name__ == "__main__":
    main()
