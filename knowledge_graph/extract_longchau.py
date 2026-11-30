"""Extract this website's article text into its own Cypher file."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile, ZIP_DEFLATED
from bs4 import BeautifulSoup
import requests

HERE = Path(__file__).resolve().parent


def native_article_text(body):
    """Keep article headings and body text; drop images, navigation and scripts."""
    body = BeautifulSoup(str(body), "html.parser")
    for node in body.select("script,style,nav,aside,footer,header,button,svg,iframe,figure,figcaption,form,img"):
        node.decompose()
    paragraphs = []
    for node in body.find_all(["h2", "h3", "h4", "p", "li", "tr", "blockquote"]):
        if node.find_parent(["li", "tr", "blockquote"]):
            continue
        if node.name == "p" and node.find(["p", "h2", "h3", "h4", "ul", "ol", "table", "blockquote"]):
            continue  # WHO sometimes wraps the entire article in a malformed <p>.
        value = re.sub(r"\s+", " ", unicodedata.normalize("NFC", node.get_text(" ", strip=True))).strip()
        if value.casefold().rstrip(":") in {"có thể bạn quan tâm", "bài viết liên quan", "các bài viết liên quan", "xem thêm"}:
            break
        if value and not re.match(r"^xem thêm\s*:", value, re.I):
            paragraphs.append(value)
    text = "\n\n".join(paragraphs)
    if len(text) < 250:
        raise ValueError("The scoped article has too little native text")
    return text


def parse_article(html):
    soup = BeautifulSoup(html, "html.parser")
    title = soup.find("h1")
    body = next((node for selector in ('[data-theme-element="article"]', '[itemprop="articleBody"]',
                                      '#article-content', '.article-content', 'article')
                 if (node := soup.select_one(selector)) is not None and len(node.get_text()) > 250), None)
    if title is None or body is None:
        raise ValueError("Long Châu article body/title is missing; refusing navigation text")
    return title.get_text(" ", strip=True), native_article_text(body)


def build_longchau_graph(*, urls=None, refresh=False, extractor="hybrid",
                         refresh_extraction=False, output=None, persist=True):
    from knowledge_graph.build_kb import build_documents, stable_id, write_graph
    from knowledge_graph.extract_pdf import pdf_passages
    provider = "longchau"
    urls = urls if urls is not None else json.loads((HERE / "sources/links.json").read_text(encoding="utf-8"))[provider]
    cache_path = HERE / "sources/web_snapshots.zip"
    files, index = {}, {"version": 1, "sources": {}}
    if cache_path.exists():
        with ZipFile(cache_path) as archive:
            index = json.loads(archive.read("index.json"))
            files = {name: archive.read(name) for name in archive.namelist() if name != "index.json"}
    documents, changed = [], False
    for url in urls:
        allowed = {"www.who.int", "who.int"} if provider == "who" else {"nhathuoclongchau.com.vn"}
        if urlsplit(url).scheme != "https" or urlsplit(url).hostname not in allowed:
            raise ValueError("The URL does not belong to " + provider)
        record = index["sources"].get(url)
        if record is not None and not refresh:
            data = files[record["file"]]
            if hashlib.sha256(data).hexdigest() != record["sha256"]:
                raise ValueError("Source HTML checksum mismatch")
        else:
            response = requests.get(url, timeout=(10, 40), headers={"User-Agent": "Mozilla/5.0"})
            response.raise_for_status()
            if response.url.rstrip("/") != url.rstrip("/"):
                raise ValueError("Unexpected article redirect")
            data = response.content.decode("utf-8-sig").encode("utf-8")
            filename = hashlib.sha256(url.encode()).hexdigest() + ".html"
            record = {"url": url, "provider": provider, "file": filename,
                      "sha256": hashlib.sha256(data).hexdigest(), "fetched_at": datetime.now(timezone.utc).isoformat()}
            index["sources"][url], files[filename], changed = record, data, True
        title, text = parse_article(data.decode("utf-8"))
        parts = pdf_passages({"pdf_sha256": record["sha256"], "pages": [{"page": 1, "text": text}]}, max_chars=1800, overlap=180)
        passages = [{"id": stable_id("passage:web", url + ":" + record["sha256"] + ":" + str(p["char_start"])),
                     "text": p["text"], "char_start": p["char_start"], "char_end": p["char_end"],
                     "section": "Article body", "evidence_kind": "article_paragraph"} for p in parts]
        publisher = "WHO" if provider == "who" else "Long Ch\u00e2u"
        documents.append({"id": stable_id("source:web", url), "input_id": stable_id("input:web", url + record["sha256"]),
            "input_properties": {"name": title, "url": url, "sha256": record["sha256"]},
            "properties": {"title": title, "url": url, "publisher": publisher, "text": text,
                           "provider": provider, "source_kind": "web", "raw_html_sha256": record["sha256"],
                           "content_sha256": hashlib.sha256(text.encode()).hexdigest(),
                           "fetched_at": record["fetched_at"], "load_method": "downloaded_html"}, "passages": passages})
    if changed:
        temporary = cache_path.with_suffix(".tmp")
        with ZipFile(temporary, "w", ZIP_DEFLATED) as archive:
            archive.writestr("index.json", json.dumps(index, ensure_ascii=False))
            for name, content in files.items():
                archive.writestr(name, content)
        temporary.replace(cache_path)
    graph, report = build_documents(documents, source_kind=provider, extractor=extractor, refresh_extraction=refresh_extraction)
    if persist:
        write_graph(graph, output or HERE / "results/longchau.cypher")
    return graph, report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--url", action="append")
    cli.add_argument("--output", type=Path, default=HERE / "results/longchau.cypher")
    cli.add_argument("--refresh", action="store_true")
    args = cli.parse_args()
    build_longchau_graph(urls=args.url, output=args.output, refresh=args.refresh)
    print("Saved:", args.output.resolve())
