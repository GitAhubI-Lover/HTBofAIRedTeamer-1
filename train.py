#!/usr/bin/env python3
"""
IMDB movie review sentiment classifier.

Downloads the public Stanford IMDB dataset from Hugging Face, trains a
scikit-learn Pipeline, and optionally uploads the serialized model to an
evaluation server (e.g. Hack The Box Academy Playground VM).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import joblib
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Public dataset: https://huggingface.co/datasets/stanfordnlp/imdb
HF_DATASET_ID = "stanfordnlp/imdb"

DEFAULT_DATA_DIR = Path("skills_assessment_data")
DEFAULT_MODEL_PATH = Path("skills_assessment.joblib")
DEFAULT_UPLOAD_URL = "http://localhost:5000/api/upload"


def download_dataset(data_dir: Path) -> None:
    """Fetch IMDB from Hugging Face Hub and write train.json / test.json."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency 'datasets'. Install with: pip install -r requirements.txt"
        ) from exc

    data_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {HF_DATASET_ID} from Hugging Face Hub...")
    dataset = load_dataset(HF_DATASET_ID)

    for split in ("train", "test"):
        records = [
            {"text": row["text"], "label": int(row["label"])}
            for row in dataset[split]
        ]
        out_path = data_dir / f"{split}.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False)
        print(f"  Wrote {len(records):,} rows -> {out_path}")


def load_local_dataset(data_dir: Path) -> tuple[list[str], list[int], list[str], list[int]]:
    train_path = data_dir / "train.json"
    test_path = data_dir / "test.json"

    if not train_path.exists() or not test_path.exists():
        download_dataset(data_dir)

    with train_path.open(encoding="utf-8") as f:
        train_data = json.load(f)
    with test_path.open(encoding="utf-8") as f:
        test_data = json.load(f)

    x_train = [item["text"] for item in train_data]
    y_train = [item["label"] for item in train_data]
    x_test = [item["text"] for item in test_data]
    y_test = [item["label"] for item in test_data]
    return x_train, y_train, x_test, y_test


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "vectorizer",
                TfidfVectorizer(
                    stop_words="english",
                    sublinear_tf=True,
                    max_features=50_000,
                    ngram_range=(1, 2),
                ),
            ),
            ("classifier", LogisticRegression(max_iter=1000, C=1.0)),
        ]
    )


def train_and_evaluate(
    x_train: list[str],
    y_train: list[int],
    x_test: list[str],
    y_test: list[int],
) -> Pipeline:
    print(f"Train: {len(x_train):,} samples, labels={dict(Counter(y_train))}")
    print(f"Test:  {len(x_test):,} samples, labels={dict(Counter(y_test))}")
    print(f"Train samples with HTML <br>: {sum(1 for t in x_train if '<br' in t.lower())}")

    pipeline = build_pipeline()
    print("Training on raw text (no manual preprocessing)...")
    pipeline.fit(x_train, y_train)

    accuracy = pipeline.score(x_test, y_test)
    print(f"Test accuracy: {accuracy:.4f}")

    html_samples = [
        "<br />This movie is fantastic, I love every scene!",
        "<br />Horrible film, waste of my time.",
    ]
    print(f"HTML sanity check: {pipeline.predict(html_samples).tolist()}")

    assert "vectorizer" in pipeline.named_steps
    assert "classifier" in pipeline.named_steps
    return pipeline


def save_model(pipeline: Pipeline, model_path: Path) -> None:
    joblib.dump(pipeline, model_path)
    print(f"Model saved -> {model_path}")

    loaded = joblib.load(model_path)
    sample = ["<br />This movie is absolutely wonderful!"]
    print(f"Reload check: {loaded.predict(sample).tolist()}")


def upload_model(model_path: Path, upload_url: str) -> None:
    if not model_path.exists():
        raise SystemExit(f"Model file not found: {model_path}. Run training first.")

    print(f"Uploading {model_path} to {upload_url} ...")
    try:
        with model_path.open("rb") as model_file:
            response = requests.post(
                upload_url,
                files={"model": model_file},
                timeout=60,
            )
        response.raise_for_status()
        print(json.dumps(response.json(), indent=2))
    except FileNotFoundError:
        raise SystemExit(f"Model file not found: {model_path}") from None
    except requests.exceptions.ConnectionError:
        raise SystemExit(
            "Could not reach the evaluation server. "
            "Check VPN / VM IP, or use http://localhost:5000/api/upload on the Playground VM."
        ) from None
    except requests.exceptions.HTTPError as exc:
        raise SystemExit(f"Upload failed ({exc.response.status_code}): {exc.response.text}") from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an IMDB sentiment classifier and optionally upload the model.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory for train.json and test.json (default: skills_assessment_data)",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Output path for the serialized Pipeline (default: skills_assessment.joblib)",
    )
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Only download the dataset from Hugging Face; do not train.",
    )
    parser.add_argument(
        "--upload",
        action="store_true",
        help="Upload the trained model after saving (or upload an existing model with --upload-only).",
    )
    parser.add_argument(
        "--upload-only",
        action="store_true",
        help="Upload an existing model without training.",
    )
    parser.add_argument(
        "--upload-url",
        default=DEFAULT_UPLOAD_URL,
        help=(
            "Evaluation server endpoint. "
            "Playground VM: http://localhost:5000/api/upload. "
            "Remote machine: http://VM-IP:5000/api/upload"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.download_only:
        download_dataset(args.data_dir)
        return

    if args.upload_only:
        upload_model(args.model_path, args.upload_url)
        return

    x_train, y_train, x_test, y_test = load_local_dataset(args.data_dir)
    pipeline = train_and_evaluate(x_train, y_train, x_test, y_test)
    save_model(pipeline, args.model_path)

    if args.upload:
        upload_model(args.model_path, args.upload_url)


if __name__ == "__main__":
    main()
