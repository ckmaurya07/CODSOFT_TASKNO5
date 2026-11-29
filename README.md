# Handwriting Studio

A Python and Streamlit app that turns typed text into handwriting-style A4 page images. It preserves the entered wording and paragraph breaks, lays the text out across multiple pages, and exports printable PDF and PNG files.

## What the model does (and does not do)

The visible handwriting is **rendered with installed handwriting fonts** using Pillow. This produces a reliable result without claiming a trained model can paint handwriting images. The included TensorFlow character-level LSTM learns next-character probabilities from plain text. When trained, those probabilities can affect subtle line-to-line variation; they do not rewrite the text and do not synthesize handwriting strokes. No pretrained handwriting-image model or handwritten-image dataset is bundled, and the sample corpus is not presented as one.

The app works without a trained model. Train the optional character predictor if you want its contextual scores included in rendering. For handwriting fonts, macOS includes the fonts used by the app; on other systems it searches for similar installed fonts and otherwise uses an italic sans-serif fallback. You can also place licensed `.ttf`, `.ttc`, or `.otf` fonts in `fonts/` and use font names matching the styles in `handwriting_generator.py`.

## Features

- Five handwriting-style choices and four A4 paper formats.
- Blue or black ink, adjustable font size, line spacing, margins, alignment, orientation, and variation.
- Paragraph and newline preservation with automatic text wrapping and pagination.
- A4 PDF download, single-page PNG or multi-page PNG ZIP, preview, and browser print dialog.
- Optional character-level LSTM training and inference, kept separate from image rendering.

## Setup

Python 3.10 or later is recommended. From this project directory:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

TensorFlow is only needed to train or use the optional LSTM. Install its extra dependency only if needed:

```bash
python -m pip install -r requirements-training.txt
```

## Run the application

```bash
streamlit run app.py
```

Enter text, choose the handwriting and page settings, and select **Generate Handwritten Text**. The app creates as many A4 pages as needed (up to 30 pages per generation). For multiple pages, the PNG download is a ZIP containing one PNG per page. PDF pages use standard A4 physical dimensions in the selected orientation.

## Train the optional character model

The starter corpus at `dataset/corpus.txt` is plain example text, not handwriting data. Replace or extend it with text you have permission to use. Larger, varied corpora generally give a more useful language model.

```bash
python -m pip install -r requirements-training.txt
python train.py
```

The model and character vocabulary are saved under `models/`. Training can take a while and benefits from a larger corpus. The app detects those files and uses the predictor's actual next-character confidence scores for subtle line variation. It never uses the model to invent or replace the user's text. The model's existence means it was trained by this script; the app does not download or imply a pretrained handwriting model.

Useful options:

```bash
python train.py --corpus dataset/corpus.txt --epochs 20 --sequence-length 64
```

## Project layout

```text
app.py                    Streamlit UI and downloads
train.py                  Optional TensorFlow character-LSTM trainer
handwriting_generator.py  Font-based page rendering and optional model inference
text_preprocessing.py     Text normalization and corpus loading
pdf_generator.py          Exact-A4 multi-page PDF export
dataset/corpus.txt        Small plain-text starter corpus
models/                   Trained model outputs (created by train.py)
generated/                Optional local output folder
```

## Notes

- Text is limited to 30,000 characters and 30 pages per generation to keep browser memory use bounded.
- Handwriting appearance depends on fonts available on the host. For consistent appearance across different machines, install the same licensed handwriting font on each host.
- The generated PDF contains page images at 180 DPI, with standard A4 page dimensions. For crisp printing, use the PDF download and print at 100% / actual size.
- The app does not upload text or depend on an external API.
# CODSOFT_TASKNO5
