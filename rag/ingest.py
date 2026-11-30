"""Index the merged Long Châu, WHO and PDF passages with source attribution.

Run after knowledge_graph.import_kb. Cache successful embeddings before any
database replacement; switch RAG to the new build atomically after preparation.
"""
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile
import time
import sys
from datetime import datetime, timezone
from openai import RateLimitError
from config.settings import DATABASE, EMBED_MODEL, EMBED_DIMENSIONS, INDEX_NAME, PROJECT_ID, KB_ID, make_driver, make_gemini

BATCH_SIZE = 4
MAX_BATCH_CHARS = 7000
MAX_EMBED_ATTEMPTS = 8
CACHE_PATH = Path(__file__).resolve().parent / "cache/.embedding_cache.json"
RESULTS_PATH = Path(__file__).with_name("results") / "ingestion.json"

# Only the graph build installed by the merged-source importer is indexed.
READ_GRAPH = """
MATCH (state:DiabetesKBState {kb_id:$kb_id})
MATCH (n:DiabetesKBPassage {kb_id:$kb_id,build_id:state.graph_build_id})
OPTIONAL MATCH (n)-[r:MENTIONS]->(m:DiabetesKBEntity)
WITH n, r, m ORDER BY m.id, r.id
WITH n, collect(DISTINCT
    CASE WHEN r IS NULL THEN null ELSE {
      relation: type(r),
      relationProperties: properties(r),
      direction: 'OUT',
      neighborLabels: labels(m),
      neighborProperties: m {.id, .name, .kind, .aliases, .canonical_id}
    } END
) AS rawEdges
RETURN elementId(n) AS source_id,
       labels(n) AS labels,
       properties(n) AS props,
       [e IN rawEdges WHERE e IS NOT NULL][0..40] AS edges
ORDER BY source_id
"""

CREATE_VECTOR_INDEX = """
CREATE VECTOR INDEX diabetes_pdf_vector_v1 IF NOT EXISTS
FOR (c:DiabetesPDFRAGChunk) ON (c.embedding)
OPTIONS {indexConfig: {
  `vector.dimensions`: 1536,
  `vector.similarity_function`: 'cosine'
}}
"""

WRITE_BATCH = """
UNWIND $items AS item
MATCH (source:DiabetesKBPassage {kb_id:$kb_id,build_id:$build_id})
WHERE elementId(source) = item.source_id
MERGE (c:DiabetesRAGChunk:DiabetesPDFRAGChunk {id: item.chunk_id})
SET c.text = item.text,
    c.project_id = $project_id,
    c.kb_id = $kb_id,
    c.build_id = $build_id,
    c.source_id = item.source_id,
    c.title = item.title,
    c.url = item.url,
    c.urls = item.urls,
    c.publisher = item.publisher,
    c.canonical_id = item.canonical_id,
    c.source_record_id = item.source_record_id,
    c.source_file = item.source_file,
    c.page_number = item.page_number,
    c.embedding = item.embedding,
    c.embedding_model = $embedding_model
MERGE (c)-[:RAG_SOURCE]->(source)
"""


def split_article(text, max_chars=1400):
    """Keep paragraph boundaries; split long paragraphs into bounded text pieces."""
    current = ""
    for paragraph in text.split("\n\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        pieces = [paragraph[i:i + max_chars] for i in range(0, len(paragraph), max_chars)]
        for piece in pieces:
            if current and len(current) + len(piece) + 2 > max_chars:
                yield current
                current = ""
            current = (current + "\n\n" + piece).strip()
    if current:
        yield current


def graph_documents(rows):
    documents = []
    for row in rows:
        props = row["props"]
        if props.get("kb_id") != KB_ID or not props.get("build_id"):
            raise ValueError("RAG input does not belong to the active knowledge-graph build")
        title, publisher, url = props["title"], props["publisher"], props["url"]
        for index, part in enumerate(split_article(props["text"])):
            documents.append({"source_id": row["source_id"], "canonical_id": None,
                              "build_id": props["build_id"], "source_record_id": props["id"],
                              "chunk_id": f"{PROJECT_ID}:{props['build_id']}:{props['id']}:{index}",
                              "title": title, "publisher": publisher, "url": url, "urls": [url],
                              "source_file": props.get("source_file"), "page_number": props.get("page_number"),
                              "text": f"Nguồn: {publisher}; Chủ đề: {title}; Mục: {props.get('section', '')}; "
                                      f"Loại bằng chứng: {props.get('evidence_kind', '')}\n{part}"})
    return documents


def document_batches(docs):
    """Keep both the number of documents and total request text small."""
    batch = []
    characters = 0
    for doc in docs:
        if batch and (len(batch) >= BATCH_SIZE or characters + len(doc["text"]) > MAX_BATCH_CHARS):
            yield batch
            batch = []
            characters = 0
        batch.append(doc)
        characters += len(doc["text"])
    if batch:
        yield batch


def quota_retry_delay(error, attempt):
    """Read Gemini RetryInfo and Retry-After without retrying daily/zero quotas."""
    body = error.body
    # The OpenAI-compatible Gemini endpoint can wrap its error object in an
    # array. Preserve quota/retry metadata instead of retrying a daily limit.
    if isinstance(body, list):
        body = next((item for item in body if isinstance(item, dict)), {})
    body = body if isinstance(body, dict) else {}
    body = body.get("error", body)
    if not isinstance(body, dict):
        body = {}
    details = body.get("details") or []
    delays = [min(2 ** attempt, 60)]
    for detail in details:
        if not isinstance(detail, dict):
            continue
        for violation in detail.get("violations", []):
            quota = (violation.get("quotaId", "") + violation.get("quotaMetric", "")).lower()
            if "perday" in quota or "per_day" in quota or str(violation.get("quotaValue")) == "0":
                raise RuntimeError(
                    "Gemini daily quota is exhausted or this model has zero quota. "
                    "Check the project's limits in Google AI Studio. Existing RAG data is preserved."
                ) from error
        delay = str(detail.get("retryDelay", ""))
        if re.fullmatch(r"\d+(?:\.\d+)?s", delay):
            delays.append(float(delay[:-1]))
    header = error.response.headers.get("retry-after", "")
    try:
        delays.append(float(header))
    except ValueError:
        pass
    match = re.search(r"retry in\s+(\d+(?:\.\d+)?)s", str(body.get("message", "")), re.I)
    if match:
        delays.append(float(match.group(1)))
    delay = max(delays) + 1
    if delay > 120:
        raise RuntimeError(
            f"Gemini asks to retry after {math.ceil(delay)} seconds. "
            "Try again later; existing RAG data is preserved."
        ) from error
    return delay


def embed_batch(ai, batch):
    for attempt in range(MAX_EMBED_ATTEMPTS):
        try:
            return ai.embeddings.create(
                model=EMBED_MODEL,
                dimensions=EMBED_DIMENSIONS,
                encoding_format="float",
                input=[item["text"] for item in batch],
            )
        except RateLimitError as error:
            delay = quota_retry_delay(error, attempt)
            if attempt == MAX_EMBED_ATTEMPTS - 1:
                raise RuntimeError(
                    f"Gemini is still rate limited after {MAX_EMBED_ATTEMPTS} attempts. "
                    "Try again later; existing RAG data is preserved."
                ) from error
            print(
                f"Gemini 429: waiting {delay:.1f}s before retry "
                f"{attempt + 1}/{MAX_EMBED_ATTEMPTS - 1}...",
                flush=True,
            )
            time.sleep(delay)


def valid_vector(vector):
    return (
        isinstance(vector, list)
        and len(vector) == EMBED_DIMENSIONS
        and all(isinstance(value, (int, float)) and math.isfinite(value) for value in vector)
        and any(value != 0 for value in vector)
    )


def embedding_cache_key(text):
    identity = f"{EMBED_MODEL}\n{EMBED_DIMENSIONS}\n{text}"
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def load_embedding_cache(path):
    try:
        saved = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    try:
        saved = json.loads(saved)
    except ValueError:
        print("Ignoring invalid embedding cache; vectors will be regenerated.", flush=True)
        return {}
    if not isinstance(saved, dict) or saved.get("version") != 1:
        return {}
    vectors = saved.get("vectors")
    if not isinstance(vectors, dict):
        return {}
    return {key: vector for key, vector in vectors.items() if valid_vector(vector)}


def save_embedding_cache(cache, path):
    """Replace the checkpoint atomically after each successful API batch."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=".embedding_cache.", suffix=".tmp", delete=False,
        ) as output:
            temporary_path = Path(output.name)
            json.dump({"version": 1, "vectors": cache}, output, allow_nan=False)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def ordered_embeddings(response, expected_count):
    # Gemini omits the protobuf default index=0; the SDK exposes it as None.
    by_index = {
        0 if item.index is None else item.index: item.embedding
        for item in response.data
    }
    if len(response.data) != expected_count or set(by_index) != set(range(expected_count)):
        indices = [item.index for item in response.data]
        raise RuntimeError(
            f"Gemini returned an incomplete or invalid embedding batch: "
            f"expected {expected_count} vectors, received {len(response.data)}, indices={indices}. "
            "Existing RAG data is preserved."
        )
    if any(not valid_vector(vector) for vector in by_index.values()):
        raise RuntimeError("Gemini returned unexpected vector dimensions or values; existing RAG data is preserved.")
    return [by_index[index] for index in range(expected_count)]


def replace_chunks(tx, payload):
    """Replace derived chunks in one transaction, after all API work succeeds."""
    builds = {item["build_id"] for item in payload}
    if len(builds) != 1:
        raise ValueError("RAG chunks must belong to exactly one build")
    build_id = next(iter(builds))
    state = tx.run("MATCH (s:DiabetesKBState {kb_id:$kb_id,graph_build_id:$build_id}) "
                   "RETURN s.graph_build_id AS build", kb_id=KB_ID, build_id=build_id).single()
    if state is None:
        raise RuntimeError("The graph changed during embedding; rerun RAG ingestion")
    tx.run("MATCH (c:DiabetesPDFRAGChunk {project_id: $project_id}) DETACH DELETE c",
           project_id=PROJECT_ID).consume()
    for start in range(0, len(payload), BATCH_SIZE):
        tx.run(
            WRITE_BATCH, items=payload[start:start + BATCH_SIZE],
            embedding_model=EMBED_MODEL,
            project_id=PROJECT_ID,
            kb_id=KB_ID, build_id=build_id,
        ).consume()
    count = tx.run("MATCH (c:DiabetesPDFRAGChunk {project_id:$project_id,build_id:$build_id})"
                   "-[:RAG_SOURCE]->(:DiabetesKBPassage) RETURN count(c) AS total",
                   project_id=PROJECT_ID, build_id=build_id).single()["total"]
    if count != len(payload):
        raise RuntimeError("Not all RAG chunks were linked; transaction rolled back")
    tx.run("MATCH (s:DiabetesKBState {kb_id:$kb_id}) SET s.rag_build_id=$build_id",
           kb_id=KB_ID, build_id=build_id).consume()


def _ingest():
    # Handle quota waits here rather than also doing the SDK's short retries.
    ai = make_gemini().with_options(max_retries=0)
    with make_driver() as driver:
        driver.verify_connectivity()
        rows, _, _ = driver.execute_query(READ_GRAPH, kb_id=KB_ID, database_=DATABASE)
        docs = graph_documents(rows)
        if not docs:
            raise RuntimeError("Neo4j chưa có node dữ liệu. Hãy import file .cypher trước.")
        print(f"Đã đọc {len(rows)} đoạn từ KG gộp Long Châu, WHO và PDF; tạo {len(docs)} đoạn RAG", flush=True)

        cache = load_embedding_cache(CACHE_PATH)
        keys = [embedding_cache_key(doc["text"]) for doc in docs]
        pending = {
            key: doc for key, doc in zip(keys, docs) if key not in cache
        }
        cached_nodes = sum(key in cache for key in keys)
        print(f"Cached embeddings: {cached_nodes}/{len(docs)} nodes", flush=True)
        for batch in document_batches(pending.values()):
            response = embed_batch(ai, batch)
            vectors = ordered_embeddings(response, len(batch))
            for doc, vector in zip(batch, vectors):
                cache[embedding_cache_key(doc["text"])] = vector
            save_embedding_cache(cache, CACHE_PATH)
            completed = sum(key in cache for key in keys)
            print(f"Embedded {completed}/{len(docs)} nodes (checkpoint saved)", flush=True)

        payload = [
            {**doc, "embedding": cache[key]} for doc, key in zip(docs, keys)
        ]

        driver.execute_query(CREATE_VECTOR_INDEX, database_=DATABASE)
        driver.execute_query("CALL db.awaitIndexes(120)", database_=DATABASE)
        with driver.session(database=DATABASE) as session:
            session.execute_write(replace_chunks, payload)
        print(f"Indexed {len(payload)} nodes in Neo4j")

        result, _, _ = driver.execute_query(
            "SHOW VECTOR INDEXES YIELD name, state "
            "WHERE name = $name RETURN name, state",
            name=INDEX_NAME, database_=DATABASE,
        )
        print("Vector index:", [dict(record) for record in result])
        if not result or result[0]["state"] != "ONLINE":
            raise RuntimeError("Vector index has not reached ONLINE; run verification after it is ready")
        verification = {"status": "indexed_and_verified", "checked_at_utc": datetime.now(timezone.utc).isoformat(),
                        "kb_id": KB_ID, "build_id": docs[0]["build_id"], "source_nodes": len(rows), "chunks": len(payload),
                        "passages": len(rows),
                        "embedding_model": EMBED_MODEL, "dimensions": EMBED_DIMENSIONS,
                        "index": INDEX_NAME, "project_id": PROJECT_ID,
                        "publishers": sorted({doc["publisher"] for doc in docs}),
                        "vector_index": [dict(record) for record in result]}
        RESULTS_PATH.parent.mkdir(exist_ok=True)
        RESULTS_PATH.write_text(json.dumps(verification, ensure_ascii=False, indent=2), encoding="utf-8")
        print("Hoàn tất. Nếu state là POPULATING, chờ đến ONLINE trước khi chat.")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        _ingest()
    except Exception as error:
        build_path = Path(__file__).resolve().parents[1] / "knowledge_graph/results/kb_build.json"
        build = json.loads(build_path.read_text(encoding="utf-8")) if build_path.exists() else {}
        RESULTS_PATH.parent.mkdir(exist_ok=True)
        RESULTS_PATH.write_text(json.dumps({
            "status": "not_verified", "kb_id": KB_ID, "build_id": build.get("build_id"),
            "checked_at_utc": datetime.now(timezone.utc).isoformat(),
            "error_type": type(error).__name__,
            "explanation": "RAG verification did not complete. Check database state before retrying; no success is claimed.",
        }, indent=2), encoding="utf-8")
        raise RuntimeError(f"RAG ingestion failed ({type(error).__name__}); see rag/results/ingestion.json.") from None


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as error:
        raise SystemExit(str(error)) from None
