from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont


DPI = 180
MAX_PAGES = 30
MAX_TEXT_CHARACTERS = 30_000
STYLES = {
    "Cursive Handwriting": (
        "/System/Library/Fonts/Supplemental/Zapfino.ttf",
        "/System/Library/Fonts/Supplemental/Savoye LET.ttc",
        "zapfino",
        "cursive",
    ),
    "Neat School Handwriting": (
        "/System/Library/Fonts/Noteworthy.ttc",
        "/System/Library/Fonts/Supplemental/Chalkboard.ttc",
        "noteworthy",
        "chalkboard",
    ),
    "Simple Handwriting": (
        "/System/Library/Fonts/Supplemental/Bradley Hand Bold.ttf",
        "/System/Library/Fonts/Noteworthy.ttc",
        "bradley",
        "noteworthy",
    ),
    "Stylish Handwriting": (
        "/System/Library/Fonts/Supplemental/Savoye LET.ttc",
        "/System/Library/Fonts/Supplemental/Zapfino.ttf",
        "savoye",
        "zapfino",
    ),
    "Natural Human Handwriting": (
        "/System/Library/Fonts/Supplemental/Bradley Hand Bold.ttf",
        "/System/Library/Fonts/Noteworthy.ttc",
        "bradley",
        "noteworthy",
    ),
}

_PAPER_COLORS = {
    "A4 Ruled Paper": (255, 254, 250),
    "A4 Plain White Paper": (255, 255, 255),
    "A4 Single Line Paper": (255, 255, 255),
    "A4 College Notebook Paper": (255, 254, 250),
}
_INK_COLORS = {"Blue Ink": (25, 55, 121), "Black Ink": (34, 34, 38)}


def _find_font(style: str) -> str | None:
    candidates = STYLES[style]
    search_dirs = [
        Path(__file__).resolve().parent / "fonts",
        Path("/usr/share/fonts/truetype"),
        Path("/usr/local/share/fonts"),
        Path("/Library/Fonts"),
        Path("/System/Library/Fonts"),
    ]
    for candidate in candidates[:2]:
        if Path(candidate).is_file():
            return candidate

    keywords = [value.lower() for value in candidates[2:]]
    for directory in search_dirs:
        if not directory.exists():
            continue
        try:
            files = sorted(
                path for path in directory.rglob("*")
                if path.is_file() and path.suffix.lower() in {".ttf", ".ttc", ".otf"}
            )
        except OSError:
            continue
        for keyword in keywords:
            match = next((path for path in files if keyword in path.name.lower()), None)
            if match:
                return str(match)

    generic_fonts = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Italic.ttf",
        "C:/Windows/Fonts/segoeuii.ttf",
    )
    return next((path for path in generic_fonts if Path(path).is_file()), None)


def _font(style: str, size_px: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    path = _find_font(style)
    if path:
        try:
            return ImageFont.truetype(path, size=size_px)
        except OSError:
            pass
    return ImageFont.load_default(size=size_px)


def _wrap_line(line: str, font: ImageFont.ImageFont, max_width: int) -> list[str]:
    if not line:
        return [""]
    wrapped: list[str] = []
    remaining = line
    while remaining:
        if font.getlength(remaining) <= max_width:
            wrapped.append(remaining)
            break
        split_at = 0
        last_space = -1
        for index, character in enumerate(remaining, start=1):
            if character.isspace():
                last_space = index
            if font.getlength(remaining[:index]) > max_width:
                split_at = last_space if last_space > 0 else index - 1
                break
        if split_at <= 0:
            split_at = 1
        wrapped.append(remaining[:split_at].rstrip())
        remaining = remaining[split_at:].lstrip()
    return wrapped


def _page_size(orientation: str) -> tuple[int, int]:
    width = round(210 / 25.4 * DPI)
    height = round(297 / 25.4 * DPI)
    return (width, height) if orientation == "Portrait" else (height, width)


def _draw_paper(image: Image.Image, paper: str, line_height: float, left_px: int) -> None:
    if paper == "A4 Plain White Paper":
        return
    draw = ImageDraw.Draw(image)
    width, height = image.size
    line_color = (201, 218, 242) if paper != "A4 Single Line Paper" else (207, 220, 239)
    top = round(DPI * 1.8 / 2.54) + round(line_height)
    y = top
    while y < height - round(DPI * 1.6 / 2.54):
        draw.line((0, y, width, y), fill=line_color, width=1)
        y += max(1, round(line_height))
    if paper == "A4 College Notebook Paper":
        margin_x = min(width - 1, left_px - round(DPI * 0.45))
        draw.line((margin_x, 0, margin_x, height), fill=(230, 160, 164), width=2)


def _stable_unit(seed: str) -> float:
    digest = hashlib.blake2b(seed.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") / ((1 << 64) - 1)


def render_pages(
    text: str,
    *,
    style: str,
    paper: str,
    ink: str,
    font_size_pt: int = 16,
    line_spacing: float = 1.5,
    left_margin_cm: float = 2.0,
    right_margin_cm: float = 1.7,
    alignment: str = "Left",
    orientation: str = "Portrait",
    variation: int = 45,
    model_scores: Sequence[float] | None = None,
) -> list[Image.Image]:
    """Render exact input text as handwriting-like, paginated A4 page images."""
    if style not in STYLES or paper not in _PAPER_COLORS or ink not in _INK_COLORS:
        raise ValueError("Choose a supported handwriting style, paper format, and pen color.")
    if alignment not in {"Left", "Center", "Right"} or orientation not in {"Portrait", "Landscape"}:
        raise ValueError("Choose a supported alignment and page orientation.")
    if not text.strip():
        raise ValueError("Text cannot be empty.")
    if len(text) > MAX_TEXT_CHARACTERS:
        raise ValueError(f"Text exceeds the {MAX_TEXT_CHARACTERS:,}-character limit.")
    if not 8 <= font_size_pt <= 32 or not 1.0 <= line_spacing <= 2.5:
        raise ValueError("Font size or line spacing is outside the supported range.")
    if not 0 <= variation <= 100:
        raise ValueError("Variation must be between 0 and 100.")

    page_width, page_height = _page_size(orientation)
    left_px = round(left_margin_cm / 2.54 * DPI)
    right_px = round(right_margin_cm / 2.54 * DPI)
    top_px = round(1.8 / 2.54 * DPI)
    bottom_px = round(1.6 / 2.54 * DPI)
    if left_px + right_px >= page_width - 100:
        raise ValueError("The selected margins leave too little room for text.")

    font = _font(style, round(font_size_pt * DPI / 72))
    ascent, descent = font.getmetrics()
    line_height = max(ascent + descent + 2, round(font.size * line_spacing))
    usable_width = page_width - left_px - right_px
    wrapped_lines = [
        segment
        for source_line in text.split("\n")
        for segment in _wrap_line(source_line, font, usable_width)
    ]
    paper_color = _PAPER_COLORS[paper]
    ink_color = _INK_COLORS[ink]
    text_seed = hashlib.sha256(text.encode("utf-8")).hexdigest()
    pages: list[Image.Image] = []
    current_page = Image.new("RGB", (page_width, page_height), paper_color)
    _draw_paper(current_page, paper, line_height, left_px)
    y = top_px
    character_index = 0
    for line_index, line in enumerate(wrapped_lines):
        if y + line_height > page_height - bottom_px:
            pages.append(current_page)
            if len(pages) >= MAX_PAGES:
                raise ValueError(f"Text requires more than the {MAX_PAGES}-page limit.")
            current_page = Image.new("RGB", (page_width, page_height), paper_color)
            _draw_paper(current_page, paper, line_height, left_px)
            y = top_px

        draw = ImageDraw.Draw(current_page)
        measured_width = min(font.getlength(line), usable_width)
        if alignment == "Center":
            x = left_px + (usable_width - measured_width) / 2
        elif alignment == "Right":
            x = page_width - right_px - measured_width
        else:
            x = left_px

        model_surprise = (
            float(np.mean(model_scores[character_index : character_index + len(line)]))
            if model_scores is not None and line and character_index < len(model_scores)
            else 0.5
        )
        amplitude = variation / 100 * (0.3 + min(1.0, max(0.0, model_surprise)))
        line_key = f"{text_seed}:{line_index}"
        x_jitter = (_stable_unit(line_key + ":x") - 0.5) * font.size * 0.08 * amplitude
        y_jitter = (_stable_unit(line_key + ":y") - 0.5) * font.size * 0.13 * amplitude
        if line:
            draw.text((round(x + x_jitter), round(y + y_jitter)), line, font=font, fill=ink_color)
        character_index += len(line)
        y += line_height

    pages.append(current_page)
    return pages


def character_variation_scores(
    text: str, model_path: str | os.PathLike[str], vocabulary: dict[str, object]
) -> list[float]:
    """Return next-character surprise scores from a trained Keras LSTM."""
    try:
        from tensorflow.keras.models import load_model
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is required to use the trained character model. Install requirements.txt."
        ) from exc

    characters = vocabulary.get("characters")
    sequence_length = vocabulary.get("sequence_length")
    if not isinstance(characters, list) or not isinstance(sequence_length, int):
        raise ValueError("The character vocabulary file is invalid.")
    if sequence_length < 1:
        raise ValueError("The model sequence length must be positive.")
    char_to_id = {character: index + 1 for index, character in enumerate(characters)}
    model = load_model(model_path, compile=False)
    contexts = np.zeros((len(text), sequence_length), dtype=np.int32)
    for position in range(len(text)):
        context = text[max(0, position - sequence_length) : position]
        encoded = [char_to_id.get(character, 0) for character in context]
        if encoded:
            contexts[position, -len(encoded) :] = encoded

    scores: list[float] = []
    for start in range(0, len(text), 256):
        predictions = model.predict(contexts[start : start + 256], verbose=0)
        for row, character in zip(predictions, text[start : start + 256]):
            actual_id = char_to_id.get(character, 0)
            probability = float(row[actual_id]) if actual_id < len(row) else 0.0
            scores.append(1.0 - min(1.0, max(0.0, probability)))
    return scores
