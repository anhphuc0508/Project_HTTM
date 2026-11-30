"""Extract native PDF text for knowledge-base construction.

Run from project/: python -m knowledge_graph.extract_pdf
The text reader has no network calls. The CLI adds grounded graph extraction
and writes results/pdf.cypher. No images, OCR or linked web pages are used.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import re

from pypdf import PdfReader

HERE = Path(__file__).resolve().parent
DEFAULT_PDF = HERE / "sources/3087_QD-BYT_Huong-dan-chan-doan-va-dieu-tri-tien-dai-thao-duong-1.pdf"
DEFAULT_OUTPUT = HERE / "results/pdf.cypher"


def has_body_text(text: str) -> bool:
    """A blank page or a page number alone is not document knowledge."""
    return bool(text.strip()) and re.fullmatch(r"\s*\d{1,4}\s*", text) is None


def extract_pdf_information(pdf_path: str | Path, *, password: str | None = None) -> dict:
    """Read native page text and its hash; never fetch links or decode images."""
    path = Path(pdf_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")
    data = path.read_bytes()
    reader = PdfReader(path)
    if reader.is_encrypted and not reader.decrypt(password or ""):
        raise ValueError("The PDF is encrypted; supply its password.")

    pages = []
    warnings = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append({"page": page_number, "text": text})
        if not has_body_text(text):
            warnings.append(f"Page {page_number}: no body text; skipped (images are ignored).")

    return {
        "pdf_file": path.name,
        "pdf_sha256": hashlib.sha256(data).hexdigest(),
        "page_count": len(pages),
        "image_policy": "ignored_no_ocr",
        "pages_without_body_text": [p["page"] for p in pages if not has_body_text(p["text"])],
        "pages": pages,
        "text": "\n\n".join(page["text"] for page in pages),
        "warnings": warnings,
    }


def pdf_passages(pdf: dict, *, max_chars: int = 3500, overlap: int = 250) -> list[dict]:
    """Read every text page; preserve exact quotes, physical pages and offsets.

    Offsets refer to pypdf's extracted page text, not PDF byte offsets. Pages
    without body text are recorded in the extraction report and skipped.
    """
    if max_chars < 300 or not 0 <= overlap < max_chars // 2:
        raise ValueError("Invalid PDF chunk size or overlap")
    passages = []
    for page in pdf["pages"]:
        if not has_body_text(page["text"]):
            continue
        text, start = page["text"], 0
        while start < len(text):
            end = min(start + max_chars, len(text))
            if end < len(text):
                # Prefer a paragraph/sentence/word boundary, retaining all text.
                boundary = max(text.rfind(separator, start + max_chars // 2, end)
                               for separator in ("\n\n", ". ", "\n", " "))
                if boundary > start:
                    end = boundary + 1
            part = text[start:end]
            if part.strip():
                passages.append({"id": f"pdf:{pdf['pdf_sha256']}:p{page['page']}:c{start}",
                                 "page_number": page["page"], "char_start": start,
                                 "char_end": end, "text": part})
            if end == len(text):
                break
            start = max(start + 1, end - overlap)
    if not passages:
        raise ValueError("PDF has no extractable content")
    return passages


def build_pdf_graph(pdf_path=DEFAULT_PDF, *, output=DEFAULT_OUTPUT, extractor="hybrid",
                    refresh_extraction=False, persist=True):
    from knowledge_graph.build_kb import build_documents, write_graph
    pdf = extract_pdf_information(pdf_path)
    parts = pdf_passages(pdf, max_chars=1800, overlap=180)
    is_byt = "BỘ Y TẾ" in pdf["pages"][0]["text"] and "3087" in pdf["pages"][0]["text"]
    title = ("Hướng dẫn chẩn đoán và điều trị tiền đái tháo đường (3087/QĐ-BYT, 2020)"
             if is_byt else Path(pdf_path).stem)
    source = {"title": title, "publisher": "Bộ Y tế" if is_byt else "Tài liệu PDF",
              "url": "urn:sha256:" + pdf["pdf_sha256"], "text": pdf["text"], "provider": "pdf",
              "page_texts": [p["text"] for p in pdf["pages"]], "source_kind": "pdf",
              "source_file": pdf["pdf_file"], "content_sha256": pdf["pdf_sha256"],
              "pdf_sha256": pdf["pdf_sha256"], "load_method": "pdf_native_text", "image_policy": pdf["image_policy"]}
    passages = [{"id": "passage:" + part["id"], **{k: v for k, v in part.items() if k != "id"},
                 "section": f"Trang PDF {part['page_number']}", "evidence_kind": "pdf_page_text"} for part in parts]
    doc = {"id": "source:pdf:" + pdf["pdf_sha256"], "input_id": "pdf:" + pdf["pdf_sha256"],
           "input_properties": {"name": pdf["pdf_file"], "sha256": pdf["pdf_sha256"],
                                "pages": pdf["page_count"], "image_policy": pdf["image_policy"],
                                "pages_without_body_text": pdf["pages_without_body_text"]},
           "properties": source, "passages": passages}
    graph, report = build_documents([doc], source_kind="pdf", extractor=extractor,
                                    refresh_extraction=refresh_extraction)
    if persist:
        if Path(output).resolve() == Path(pdf_path).resolve():
            raise ValueError("Output must differ from the input PDF")
        write_graph(graph, output)
    return graph, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", nargs="?", type=Path, default=DEFAULT_PDF)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--extractor", choices=("rules", "hybrid"), default="hybrid")
    parser.add_argument("--refresh-extraction", action="store_true")
    args = parser.parse_args()
    if args.output.resolve() == args.pdf.resolve():
        parser.error("Output must be different from the input PDF.")
    _, result = build_pdf_graph(args.pdf, output=args.output, extractor=args.extractor,
                                refresh_extraction=args.refresh_extraction)
    print(f"Extracted {len(result['pages_processed'])}/{result['page_count']} text pages; images ignored.")
    print(f"Saved: {args.output.resolve()}")


if __name__ == "__main__":
    main()
