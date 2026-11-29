from __future__ import annotations

import base64
import io
import json
import zipfile
from pathlib import Path

import streamlit as st

from handwriting_generator import (
    DPI,
    MAX_TEXT_CHARACTERS,
    STYLES,
    character_variation_scores,
    render_pages,
)
from pdf_generator import build_pdf
from text_preprocessing import normalize_text


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "char_lstm.keras"
VOCAB_PATH = ROOT / "models" / "char_vocab.json"

st.set_page_config(
    page_title="Ink & Paper | Handwriting Studio",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root { --ink: #263b78; --purple: #7658cc; --muted: #64708a; }
    .stApp { background: linear-gradient(135deg, #f8faff 0%, #fff 58%, #fbf9ff 100%); }
    [data-testid="stHeader"] { background: transparent; }
    .hero { padding: 1.5rem 1.7rem 1.1rem; border: 1px solid #e8ebf7;
      border-radius: 22px; background: linear-gradient(110deg,#fff 5%,#f3f5ff 100%);
      box-shadow: 0 12px 32px rgba(48, 57, 110, .06); margin-bottom: 1.2rem; }
    .eyebrow { color: #7658cc; font-weight: 700; text-transform: uppercase;
      letter-spacing: .12em; font-size: .75rem; }
    .hero h1 { margin: .25rem 0; color: #202a49; font-size: 2rem; }
    .hero p { color: #64708a; margin: 0; }
    .section-title { color: #263b78; font-weight: 700; font-size: 1.05rem; }
    div.stButton > button[kind="primary"] { border: 0; border-radius: 12px;
      background: linear-gradient(100deg,#435fc4,#7957cc); font-weight: 700;
      min-height: 3rem; box-shadow: 0 8px 18px rgba(84, 79, 190, .18); }
    div.stButton > button[kind="primary"]:hover { filter: brightness(1.05); }
    [data-testid="stSidebar"] {
      background: #f7f8ff; border-right: 1px solid #e9ebf5;
      color-scheme: light; color: #26304a !important;
    }
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] {
      color: #26304a !important;
    }
    [data-testid="stImage"] img { border: 1px solid #e1e4ec; border-radius: 6px;
      box-shadow: 0 8px 24px rgba(31, 41, 71, .12); }
    .hint { color: #64708a; font-size: .88rem; }
    </style>
    <div class="hero">
      <div class="eyebrow">Handwriting studio</div>
      <h1>Turn your words into ink.</h1>
      <p>Keep your text intact, choose a page and pen, then create print-ready A4 sheets.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## Page & pen")
    paper = st.selectbox(
        "Paper format",
        [
            "A4 Ruled Paper",
            "A4 Plain White Paper",
            "A4 Single Line Paper",
            "A4 College Notebook Paper",
        ],
    )
    ink_name = st.selectbox("Pen color", ["Blue Ink", "Black Ink"])
    orientation = st.radio("Page orientation", ["Portrait", "Landscape"], horizontal=True)
    st.divider()
    st.markdown("## Handwriting")
    style = st.radio(
        "Choose a style",
        list(STYLES),
        index=1,
        captions=[
            "Flowing, joined-letter font",
            "Clear and classroom-like",
            "Balanced everyday writing",
            "Decorative, elegant lettering",
            "Casual, human-looking strokes",
        ],
    )
    handwriting_size = st.slider("Handwriting size (pt)", 10, 26, 16)
    line_spacing = st.slider("Line spacing", 1.0, 2.2, 1.5, 0.05)
    variation = st.slider("Handwriting variation", 0, 100, 45, help="Adds subtle, repeatable changes to line placement.")
    st.divider()
    st.markdown("## Page layout")
    left_margin = st.slider("Left margin (cm)", 0.8, 4.0, 2.0, 0.1)
    right_margin = st.slider("Right margin (cm)", 0.8, 4.0, 1.7, 0.1)
    alignment = st.selectbox("Text alignment", ["Left", "Center", "Right"])

st.markdown('<div class="section-title">Your text</div>', unsafe_allow_html=True)
text = st.text_area(
    "Type or paste text",
    height=245,
    placeholder="Write a letter, notes, an assignment, or a few paragraphs…",
    label_visibility="collapsed",
    key="source_text",
)
st.caption("Paragraph breaks and line breaks are kept. Keep the text under 30,000 characters.")

if st.button("✍️  Generate Handwritten Text", type="primary", use_container_width=True):
    normalized = normalize_text(text)
    if not normalized.strip():
        st.error("Enter some text before generating a page.")
    elif len(normalized) > MAX_TEXT_CHARACTERS:
        st.error(f"Text is too long. The limit is {MAX_TEXT_CHARACTERS:,} characters.")
    else:
        model_scores: list[float] | None = None
        if MODEL_PATH.exists():
            if not VOCAB_PATH.exists():
                st.error("The trained model is present but its vocabulary file is missing. Retrain it with train.py.")
                st.stop()
            try:
                vocabulary = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
                model_scores = character_variation_scores(normalized, MODEL_PATH, vocabulary)
            except (ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
                st.error(f"The trained character model could not be loaded: {exc}")
                st.stop()
        try:
            pages = render_pages(
                normalized,
                style=style,
                paper=paper,
                ink=ink_name,
                font_size_pt=handwriting_size,
                line_spacing=line_spacing,
                left_margin_cm=left_margin,
                right_margin_cm=right_margin,
                alignment=alignment,
                orientation=orientation,
                variation=variation,
                model_scores=model_scores,
            )
            st.session_state["handwriting_pages"] = pages
            st.session_state["handwriting_options"] = {
                "orientation": orientation,
                "style": style,
                "paper": paper,
                "ink": ink_name,
            }
        except (ValueError, OSError, RuntimeError) as exc:
            st.error(f"Could not generate the pages: {exc}")

if MODEL_PATH.exists():
    st.caption("Character-level LSTM found: its next-character predictions influence subtle line variation only; your text is not rewritten.")
else:
    st.caption("No trained LSTM found. Text rendering works without it; train one with `python train.py` to enable context-based variation.")

pages = st.session_state.get("handwriting_pages")
if pages:
    options = st.session_state["handwriting_options"]
    st.divider()
    st.markdown(f'<div class="section-title">Preview · {len(pages)} A4 page{"s" if len(pages) != 1 else ""}</div>', unsafe_allow_html=True)
    for index, page in enumerate(pages, start=1):
        st.caption(f"Page {index}")
        st.image(page, use_container_width=True)

    pdf_bytes = build_pdf(pages, options["orientation"])
    png_bytes = []
    for page in pages:
        buffer = io.BytesIO()
        page.save(buffer, format="PNG", dpi=(DPI, DPI), optimize=True)
        png_bytes.append(buffer.getvalue())

    first, second = st.columns(2)
    with first:
        st.download_button(
            "Download print-ready A4 PDF",
            data=pdf_bytes,
            file_name="handwritten_pages.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    with second:
        if len(png_bytes) == 1:
            png_download = png_bytes[0]
            png_name = "handwritten_page.png"
            png_mime = "image/png"
        else:
            zip_buffer = io.BytesIO()
            with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as archive:
                for index, data in enumerate(png_bytes, start=1):
                    archive.writestr(f"handwritten_page_{index:02}.png", data)
            png_download = zip_buffer.getvalue()
            png_name = "handwritten_pages_png.zip"
            png_mime = "application/zip"
        st.download_button(
            "Download PNG" if len(pages) == 1 else "Download PNG pages (ZIP)",
            data=png_download,
            file_name=png_name,
            mime=png_mime,
            use_container_width=True,
        )

    print_images = "".join(
        f'<img src="data:image/png;base64,{base64.b64encode(data).decode("ascii")}" />'
        for data in png_bytes
    )
    print_document = f"""
    <html><head><style>
    body {{ margin: 12px; font-family: sans-serif; text-align:center; color:#263b78; }}
    button {{ padding:10px 18px; border:0; border-radius:8px; background:#435fc4; color:white; cursor:pointer; }}
    img {{ display:block; width:min(100%, 850px); height:auto; margin:18px auto; }}
    @media print {{ body {{ margin:0; }} button {{ display:none; }}
      img {{ width:100%; max-height:100vh; object-fit:contain; margin:0; }}
      img:not(:last-child) {{ page-break-after:always; }}
      @page {{ size: A4 {options["orientation"].lower()}; margin:0; }} }}
    </style></head><body><button onclick="window.print()">Print pages</button>{print_images}</body></html>
    """
    st.components.v1.html(print_document, height=75, scrolling=False)
else:
    st.info("Your handwritten preview will appear here after generation.")
