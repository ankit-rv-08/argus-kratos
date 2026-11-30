"""Download and prepare the Financial PhraseBank dataset with reproducible train/test splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from datasets import load_dataset
from sklearn.model_selection import train_test_split

LABEL_MAP = {
    0: {"sentiment": "Bearish", "sentiment_label": "negative"},
    1: {"sentiment": "Neutral", "sentiment_label": "neutral"},
    2: {"sentiment": "Bullish", "sentiment_label": "positive"},
}


def prepare_dataset(
    output_dir: str | Path = "benchmarks/data",
    test_size: float = 0.20,
    random_state: int = 42,
) -> dict[str, Any]:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print("Loading Financial PhraseBank dataset...")
    raw_dataset = load_dataset("warwickai/financial_phrasebank_mirror", "default")
    records = []
    for idx, item in enumerate(raw_dataset["train"]):
        label_int = int(item["label"])
        info = LABEL_MAP.get(label_int, {"sentiment": "Neutral", "sentiment_label": "neutral"})
        records.append({
            "id": idx,
            "text": item["sentence"].strip(),
            "label": label_int,
            "sentiment": info["sentiment"],
            "sentiment_label": info["sentiment_label"],
        })

    labels = [r["label"] for r in records]

    train_records, test_records = train_test_split(
        records,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )

    train_file = out_path / "train.jsonl"
    test_file = out_path / "test.jsonl"

    with train_file.open("w", encoding="utf-8") as f:
        for r in train_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with test_file.open("w", encoding="utf-8") as f:
        for r in test_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "total_records": len(records),
        "train_count": len(train_records),
        "test_count": len(test_records),
        "train_distribution": {
            k: sum(1 for r in train_records if r["sentiment"] == k)
            for k in ["Bearish", "Neutral", "Bullish"]
        },
        "test_distribution": {
            k: sum(1 for r in test_records if r["sentiment"] == k)
            for k in ["Bearish", "Neutral", "Bullish"]
        },
        "train_file": str(train_file),
        "test_file": str(test_file),
    }

    meta_file = out_path / "dataset_metadata.json"
    with meta_file.open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(f"Prepared {len(train_records)} train and {len(test_records)} test samples.")
    print(f"Train distribution: {stats['train_distribution']}")
    print(f"Test distribution: {stats['test_distribution']}")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare Financial PhraseBank dataset split.")
    parser.add_argument("--output-dir", default="benchmarks/data", help="Output directory")
    parser.add_argument("--test-size", type=float, default=0.20, help="Fraction of test split")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    args = parser.parse_args()

    prepare_dataset(output_dir=args.output_dir, test_size=args.test_size, random_state=args.seed)
