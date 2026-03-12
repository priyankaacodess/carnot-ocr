from __future__ import annotations

import argparse
import csv
import json
import unicodedata
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from ocr_model import OCRModel

SAMPLES = [
    {"language": "English", "code": "en", "text": "Invoice Number: INV-2451"},
    {"language": "English", "code": "en", "text": "Total Amount: 189.75 USD"},
    {"language": "Hindi", "code": "hi", "text": "चालान संख्या: २४५१"},
    {"language": "Hindi", "code": "hi", "text": "कुल राशि: १८९ रुपये"},
    {"language": "Chinese", "code": "ch_sim", "text": "发票编号：2451"},
    {"language": "Chinese", "code": "ch_sim", "text": "总金额：189元"},
]

FONT_CANDIDATES = {
    "en": [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ],
    "hi": [
        "/System/Library/Fonts/Supplemental/Devanagari Sangam MN.ttc",
        "/System/Library/Fonts/Supplemental/ITFDevanagari.ttc",
        "/System/Library/Fonts/Kohinoor.ttc",
    ],
    "ch_sim": [
        "/System/Library/Fonts/Supplemental/Songti.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
    ],
}


def pick_font(language_code: str, size: int = 84) -> ImageFont.FreeTypeFont:
    candidates = FONT_CANDIDATES.get(language_code, [])
    for font_path in candidates:
        path = Path(font_path)
        if path.exists():
            try:
                return ImageFont.truetype(str(path), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def synthesize_image(text: str, language_code: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    image = Image.new("RGB", (1600, 280), color=(255, 255, 255))
    draw = ImageDraw.Draw(image)
    font = pick_font(language_code)

    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    text_w = right - left
    text_h = bottom - top

    x = max(40, (image.width - text_w) // 2)
    y = max(40, (image.height - text_h) // 2)

    draw.text((x, y), text, fill=(0, 0, 0), font=font)
    image.save(output_path)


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
            curr.append(min(
                prev[j] + 1,
                curr[j - 1] + 1,
                prev[j - 1] + cost,
            ))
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


def evaluate(output_dir: Path, gpu: bool = False) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    models = {
        "en": OCRModel(languages=["en"], gpu=gpu),
        "hi": OCRModel(languages=["hi", "en"], gpu=gpu),
        "ch_sim": OCRModel(languages=["ch_sim", "en"], gpu=gpu),
    }

    rows = []
    for idx, sample in enumerate(SAMPLES, start=1):
        image_path = image_dir / f"sample_{idx:02d}_{sample['code']}.png"
        synthesize_image(sample["text"], sample["code"], image_path)

        model = models[sample["code"]]
        predicted = model.extract_text(image_path)
        accuracy = char_accuracy(sample["text"], predicted)

        rows.append(
            {
                "id": idx,
                "language": sample["language"],
                "code": sample["code"],
                "expected": sample["text"],
                "predicted": predicted,
                "char_accuracy": round(accuracy, 4),
                "image": str(image_path),
            }
        )

    summary = {}
    for row in rows:
        key = row["language"]
        summary.setdefault(key, []).append(row["char_accuracy"])

    language_accuracy = {
        language: round(sum(scores) / len(scores), 4)
        for language, scores in summary.items()
    }
    overall_accuracy = round(sum(row["char_accuracy"] for row in rows) / len(rows), 4)

    payload = {
        "overall_char_accuracy": overall_accuracy,
        "language_char_accuracy": language_accuracy,
        "samples": rows,
    }

    with (output_dir / "evaluation.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    with (output_dir / "evaluation.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["id", "language", "code", "expected", "predicted", "char_accuracy", "image"],
        )
        writer.writeheader()
        writer.writerows(rows)

    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate multilingual OCR accuracy")
    parser.add_argument(
        "--output-dir",
        default="artifacts/evaluation",
        help="Directory where generated images and metrics will be saved",
    )
    parser.add_argument("--gpu", action="store_true", help="Enable GPU for OCR")
    args = parser.parse_args()

    result = evaluate(Path(args.output_dir), gpu=args.gpu)

    print(f"Overall character accuracy: {result['overall_char_accuracy']:.2%}")
    for language, score in result["language_char_accuracy"].items():
        print(f"  {language}: {score:.2%}")
    print(f"Saved results to: {Path(args.output_dir).resolve()}")
