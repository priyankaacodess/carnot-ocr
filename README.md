# Multilingual OCR Baseline

This project implements a practical OCR baseline with `easyocr` and includes an evaluation script for multiple languages.

## What is included

- `src/ocr_model.py`: OCR wrapper + CLI for extracting text from an image
- `src/evaluate_multilingual.py`: Generates multilingual test images and computes character-level accuracy
- `src/evaluate_real_docs.py`: Evaluates OCR on real PDFs/images from `data/real_docs`
- `artifacts/evaluation/`: Output folder for generated images + metrics

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run OCR on one image

```bash
python src/ocr_model.py /absolute/path/to/image.png --languages en,hi,ch_sim
```

## Run multilingual evaluation

```bash
PYTHONPATH=src python src/evaluate_multilingual.py --output-dir artifacts/evaluation
```

Outputs:

- `artifacts/evaluation/evaluation.json`
- `artifacts/evaluation/evaluation.csv`
- `artifacts/evaluation/images/*.png`

## Run on real sample docs

1) Add your real sample files to:

- `data/real_docs/` (supported: `.pdf`, `.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`, `.bmp`, `.webp`)

2) Optional: add ground truth for strict accuracy in:

- `data/ground_truth.csv` with columns: `file,page,expected_text`

3) Run:

```bash
PYTHONPATH=src python src/evaluate_real_docs.py \
  --input-dir data/real_docs \
  --output-dir artifacts/real_docs \
  --languages en,hi,ch_sim \
  --max-files 10 \
  --max-pages-per-pdf 200 \
  --recursive
```

Outputs:

- `artifacts/real_docs/real_docs_evaluation.json`
- `artifacts/real_docs/real_docs_evaluation.csv`

## Notes

- First run downloads EasyOCR models; this can take a few minutes.
- Current benchmark uses synthetic printed text samples (English, Hindi, Chinese).
- `real_docs` accuracy is strict only when reference text exists (from `ground_truth.csv` or PDF text layer fallback).
