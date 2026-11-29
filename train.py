from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from text_preprocessing import read_training_text


ROOT = Path(__file__).resolve().parent


def train(
    corpus_path: Path,
    model_path: Path,
    vocabulary_path: Path,
    *,
    epochs: int = 20,
    sequence_length: int = 64,
    batch_size: int = 128,
) -> None:
    """Train a character next-symbol predictor from a plain-text corpus."""
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("Training requires TensorFlow. Install it with `pip install tensorflow`.") from exc

    text = read_training_text(str(corpus_path))
    characters = sorted(set(text))
    if len(text) < sequence_length + 2 or len(characters) < 2:
        raise ValueError(
            f"The corpus must contain at least {sequence_length + 2} characters and two distinct symbols."
        )
    char_to_id = {character: index + 1 for index, character in enumerate(characters)}
    encoded = np.fromiter((char_to_id[character] for character in text), dtype=np.int32)
    usable_length = len(encoded) - sequence_length
    inputs = np.zeros((usable_length, sequence_length), dtype=np.int32)
    targets = np.empty(usable_length, dtype=np.int32)
    for index in range(usable_length):
        inputs[index] = encoded[index : index + sequence_length]
        targets[index] = encoded[index + sequence_length]

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(sequence_length,), dtype="int32"),
            tf.keras.layers.Embedding(len(characters) + 1, 96, mask_zero=True),
            tf.keras.layers.LSTM(192),
            tf.keras.layers.Dense(len(characters) + 1, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        inputs,
        targets,
        epochs=epochs,
        batch_size=min(batch_size, len(inputs)),
        validation_split=0.1 if len(inputs) >= 20 else 0.0,
        shuffle=True,
    )
    model_path.parent.mkdir(parents=True, exist_ok=True)
    vocabulary_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    vocabulary_path.write_text(
        json.dumps(
            {"characters": characters, "sequence_length": sequence_length},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved character predictor to {model_path}")
    print("This model predicts text characters; it is not a handwriting-image synthesis model.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=ROOT / "dataset" / "corpus.txt")
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "char_lstm.keras")
    parser.add_argument("--vocabulary", type=Path, default=ROOT / "models" / "char_vocab.json")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--sequence-length", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=128)
    arguments = parser.parse_args()
    if arguments.epochs < 1 or arguments.sequence_length < 1 or arguments.batch_size < 1:
        parser.error("epochs, sequence-length, and batch-size must be positive integers.")
    train(
        arguments.corpus,
        arguments.model,
        arguments.vocabulary,
        epochs=arguments.epochs,
        sequence_length=arguments.sequence_length,
        batch_size=arguments.batch_size,
    )


if __name__ == "__main__":
    main()
