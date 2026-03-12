from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Any, Iterable, Sequence

import easyocr

DEFAULT_LANGUAGES = ["en", "hi", "ch_sim"]
warnings.filterwarnings(
    "ignore",
    message="'pin_memory' argument is set as true but not supported on MPS now, device pinned memory won't be used.",
)


class OCRModel:
    """Lightweight wrapper around EasyOCR for consistent usage in this repo."""

    def __init__(self, languages: Sequence[str] | None = None, gpu: bool = False) -> None:
        self.languages = list(languages or DEFAULT_LANGUAGES)
        self.readers = self._build_readers(self.languages, gpu=gpu)

    @staticmethod
    def _build_readers(languages: Sequence[str], gpu: bool) -> list[easyocr.Reader]:
        try:
            return [easyocr.Reader(list(languages), gpu=gpu, verbose=False)]
        except ValueError as exc:
            # Some script models (for example ch_sim) cannot share one Reader with all languages.
            if "only compatible with English" not in str(exc):
                raise

            readers: list[easyocr.Reader] = []
            langs = {lang.strip() for lang in languages if lang.strip()}
            langs.add("en")
            for lang in sorted(langs):
                if lang == "en":
                    continue
                readers.append(easyocr.Reader([lang, "en"], gpu=gpu, verbose=False))
            if not readers:
                readers.append(easyocr.Reader(["en"], gpu=gpu, verbose=False))
            return readers

    @staticmethod
    def _coerce_image_input(image_input: Any) -> Any:
        if isinstance(image_input, (str, Path)):
            path = Path(image_input)
            if not path.exists():
                raise FileNotFoundError(f"Image not found: {path}")
            return str(path)
        return image_input

    def _best_prediction(self, image_input: Any) -> list[tuple[str, float]]:
        payload = self._coerce_image_input(image_input)
        best_prediction: list[tuple[str, float]] = []
        best_score = -1
        for reader in self.readers:
            rows = reader.readtext(payload, detail=1, paragraph=False)
            current: list[tuple[str, float]] = []
            for row in rows:
                if len(row) < 3:
                    continue
                text = str(row[1]).strip()
                if not text:
                    continue
                confidence = float(row[2])
                current.append((text, confidence))

            score = len("".join(text for text, _ in current))
            if score > best_score:
                best_score = score
                best_prediction = current
        return best_prediction

    def extract_lines(self, image_input: Any) -> list[str]:
        return [text for text, _ in self._best_prediction(image_input)]

    def extract_text(self, image_input: Any, separator: str = " ") -> str:
        return separator.join(self.extract_lines(image_input))

    def extract_with_confidence(self, image_input: Any, separator: str = " ") -> dict[str, Any]:
        prediction = self._best_prediction(image_input)
        lines = [text for text, _ in prediction]
        confidences = [conf for _, conf in prediction]
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        return {
            "lines": lines,
            "text": separator.join(lines),
            "avg_confidence": round(avg_confidence, 4),
        }



def _parse_languages(raw: str | None) -> Iterable[str]:
    if not raw:
        return DEFAULT_LANGUAGES
    return [item.strip() for item in raw.split(",") if item.strip()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run OCR on a single image")
    parser.add_argument("image", help="Path to the image file")
    parser.add_argument(
        "--languages",
        default=",".join(DEFAULT_LANGUAGES),
        help="Comma-separated EasyOCR language codes, e.g. en,hi,ch_sim",
    )
    parser.add_argument("--gpu", action="store_true", help="Enable GPU")

    args = parser.parse_args()

    model = OCRModel(languages=list(_parse_languages(args.languages)), gpu=args.gpu)
    text = model.extract_text(args.image)
    print(text)
