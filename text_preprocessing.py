from __future__ import annotations

import unicodedata


def normalize_text(text: str) -> str:
    """Normalize platform line endings and tabs without changing paragraph breaks."""
    normalized = unicodedata.normalize("NFC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    return normalized.expandtabs(4)


def read_training_text(path: str) -> str:
    """Load and normalize a UTF-8 character-model training corpus."""
    with open(path, encoding="utf-8") as corpus_file:
        return normalize_text(corpus_file.read())
