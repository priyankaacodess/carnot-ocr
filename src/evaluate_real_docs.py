from __future__ import annotations

import argparse
import csv
import json
import unicodedata
from pathlib import Path
from typing import Any

import fitz
import numpy as np
from pypdf import PdfReader

from ocr_model import OCRModel

SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
SUPPORTED_DOC_EXTENSIONS = SUPPORTED_IMAGE_EXTENSIONS | {".pdf"}


def parse_languages(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def normalize(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    chars = []
    for ch in normalized:
        if ch.isspace():
            continue
        if unicodedata.category(ch).startswith("P"):
            continue
        chars.append(ch.casefold())
    return "".join(chars)


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def char_accuracy(expected: str, predicted: str) -> float:
    exp = normalize(expected)
    pred = normalize(predicted)
    if not exp and not pred:
        return 1.0
    if not exp:
        return 0.0
    distance = levenshtein(exp, pred)
    return max(0.0, 1.0 - distance / len(exp))


def detect_script(text: str) -> str:
    counts = {"Latin": 0, "Devanagari": 0, "CJK": 0, "Arabic": 0, "Other": 0}
    for ch in text:
        if ch.isspace():
            continue
        code = ord(ch)
        if 0x0900 <= code <= 0x097F:
            counts["Devanagari"] += 1
        elif (
            0x4E00 <= code <= 0x9FFF
            or 0x3400 <= code <= 0x4DBF
            or 0x3000 <= code <= 0x303F
        ):
            counts["CJK"] += 1
        elif 0x0600 <= code <= 0x06FF:
            counts["Arabic"] += 1
        elif "LATIN" in unicodedata.name(ch, ""):
            counts["Latin"] += 1
        else:
            counts["Other"] += 1

    winner, value = max(counts.items(), key=lambda item: item[1])
    if value == 0:
        return "Unknown"
    return winner


def collect_documents(input_dir: Path, recursive: bool) -> list[Path]:
    iterator = input_dir.rglob("*") if recursive else input_dir.glob("*")
    files = [
        path
        for path in iterator
        if path.is_file() and path.suffix.lower() in SUPPORTED_DOC_EXTENSIONS
    ]
    return sorted(files)


def load_ground_truth(path: Path | None) -> dict[tuple[str, int], str]:
    if path is None or not path.exists():
        return {}

    data: dict[tuple[str, int], str] = {}
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            file_name = (row.get("file") or "").strip()
            if not file_name:
                continue
            try:
                page = int(row.get("page", "1"))
            except ValueError:
                page = 1
            expected = (row.get("expected_text") or "").strip()
            data[(file_name, page)] = expected
    return data


def extract_pdf_text_layer(path: Path, max_pages: int) -> list[str]:
    reader = PdfReader(str(path))
    pages = min(len(reader.pages), max_pages)
    text_by_page: list[str] = []
    for idx in range(pages):
        try:
            text = reader.pages[idx].extract_text() or ""
        except Exception:
            text = ""
        text_by_page.append(text.strip())
    return text_by_page


def render_pdf_page(doc: fitz.Document, page_index: int, dpi: int) -> np.ndarray:
    page = doc.load_page(page_index)
    matrix = fitz.Matrix(dpi / 72.0, dpi / 72.0)
    pixmap = page.get_pixmap(matrix=matrix, alpha=False)
    image = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(pixmap.height, pixmap.width, 3)
    return image


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    referenced_rows = [row for row in rows if row["reference_text"]]
    overall_accuracy = (
        round(sum(row["char_accuracy"] for row in referenced_rows) / len(referenced_rows), 4)
        if referenced_rows
        else None
    )
    avg_confidence = (
        round(sum(row["ocr_avg_confidence"] for row in rows) / len(rows), 4)
        if rows
        else 0.0
    )

    by_script_conf: dict[str, list[float]] = {}
    by_script_acc: dict[str, list[float]] = {}
    for row in rows:
        by_script_conf.setdefault(row["detected_script"], []).append(row["ocr_avg_confidence"])
        if row["reference_text"]:
            by_script_acc.setdefault(row["detected_script"], []).append(row["char_accuracy"])

    script_confidence = {
        script: round(sum(values) / len(values), 4) for script, values in by_script_conf.items()
    }
    script_accuracy = {
        script: round(sum(values) / len(values), 4) for script, values in by_script_acc.items()
    }

    return {
        "pages_processed": len(rows),
        "pages_with_reference": len(referenced_rows),
        "overall_char_accuracy": overall_accuracy,
        "overall_avg_confidence": avg_confidence,
        "script_avg_confidence": script_confidence,
        "script_char_accuracy": script_accuracy,
    }


def evaluate(
    input_dir: Path,
    output_dir: Path,
    languages: list[str],
    max_files: int,
    max_pages_per_pdf: int,
    recursive: bool,
    dpi: int,
    ground_truth_csv: Path | None,
    gpu: bool,
) -> dict[str, Any]:
    docs = collect_documents(input_dir, recursive=recursive)[:max_files]
    ground_truth = load_ground_truth(ground_truth_csv)
    model = OCRModel(languages=languages, gpu=gpu)

    rows: list[dict[str, Any]] = []
    for doc_path in docs:
        ext = doc_path.suffix.lower()
        if ext == ".pdf":
            reference_pages = extract_pdf_text_layer(doc_path, max_pages=max_pages_per_pdf)
            pdf_doc = fitz.open(str(doc_path))
            total_pages = min(pdf_doc.page_count, max_pages_per_pdf)
            for page_idx in range(total_pages):
                image = render_pdf_page(pdf_doc, page_idx, dpi=dpi)
                pred = model.extract_with_confidence(image)

                page_number = page_idx + 1
                reference_key = (doc_path.name, page_number)
                reference_text = ground_truth.get(reference_key) or (
                    reference_pages[page_idx] if page_idx < len(reference_pages) else ""
                )
                reference_source = (
                    "ground_truth_csv"
                    if reference_key in ground_truth
                    else ("pdf_text_layer" if reference_text else "")
                )
                accuracy = (
                    round(char_accuracy(reference_text, pred["text"]), 4) if reference_text else None
                )

                rows.append(
                    {
                        "file": str(doc_path),
                        "file_name": doc_path.name,
                        "page": page_number,
                        "type": "pdf",
                        "detected_script": detect_script(reference_text or pred["text"]),
                        "ocr_text": pred["text"],
                        "ocr_avg_confidence": pred["avg_confidence"],
                        "reference_text": reference_text,
                        "reference_source": reference_source,
                        "char_accuracy": accuracy,
                    }
                )
            pdf_doc.close()
        else:
            pred = model.extract_with_confidence(str(doc_path))
            reference_key = (doc_path.name, 1)
            reference_text = ground_truth.get(reference_key, "")
            accuracy = round(char_accuracy(reference_text, pred["text"]), 4) if reference_text else None
            rows.append(
                {
                    "file": str(doc_path),
                    "file_name": doc_path.name,
                    "page": 1,
                    "type": "image",
                    "detected_script": detect_script(reference_text or pred["text"]),
                    "ocr_text": pred["text"],
                    "ocr_avg_confidence": pred["avg_confidence"],
                    "reference_text": reference_text,
                    "reference_source": "ground_truth_csv" if reference_text else "",
                    "char_accuracy": accuracy,
                }
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize(rows)
    payload = {"summary": summary, "rows": rows}

    with (output_dir / "real_docs_evaluation.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    with (output_dir / "real_docs_evaluation.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "file",
                "file_name",
                "page",
                "type",
                "detected_script",
                "ocr_avg_confidence",
                "char_accuracy",
                "reference_source",
                "reference_text",
                "ocr_text",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run OCR evaluation on real documents")
    parser.add_argument(
        "--input-dir",
        default="data/real_docs",
        help="Directory containing real documents (pdf/png/jpg/tif)",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/real_docs",
        help="Directory to save evaluation outputs",
    )
    parser.add_argument(
        "--languages",
        default="en,hi,ch_sim",
        help="Comma-separated EasyOCR language codes",
    )
    parser.add_argument("--max-files", type=int, default=10, help="Max files to process")
    parser.add_argument(
        "--max-pages-per-pdf",
        type=int,
        default=200,
        help="Max pages to OCR from each PDF",
    )
    parser.add_argument("--dpi", type=int, default=220, help="PDF rendering DPI")
    parser.add_argument("--recursive", action="store_true", help="Scan folders recursively")
    parser.add_argument(
        "--ground-truth-csv",
        default="data/ground_truth.csv",
        help="Optional CSV with columns: file,page,expected_text",
    )
    parser.add_argument("--gpu", action="store_true", help="Enable GPU")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    ground_truth_csv = Path(args.ground_truth_csv)

    if not input_dir.exists():
        raise FileNotFoundError(
            f"Input directory not found: {input_dir}. Add your sample docs there first."
        )

    result = evaluate(
        input_dir=input_dir,
        output_dir=output_dir,
        languages=parse_languages(args.languages),
        max_files=args.max_files,
        max_pages_per_pdf=args.max_pages_per_pdf,
        recursive=args.recursive,
        dpi=args.dpi,
        ground_truth_csv=ground_truth_csv if ground_truth_csv.exists() else None,
        gpu=args.gpu,
    )

    summary = result["summary"]
    print(f"Pages processed: {summary['pages_processed']}")
    print(f"Pages with reference: {summary['pages_with_reference']}")
    if summary["overall_char_accuracy"] is None:
        print("Overall character accuracy: N/A (no reference text provided)")
    else:
        print(f"Overall character accuracy: {summary['overall_char_accuracy']:.2%}")
    print(f"Overall avg OCR confidence: {summary['overall_avg_confidence']:.2%}")
    print(f"Saved results to: {output_dir.resolve()}")
