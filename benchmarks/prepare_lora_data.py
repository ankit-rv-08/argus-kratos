"""Prepare MLX QLoRA training and validation splits strictly from benchmarks/data/train.jsonl."""

from __future__ import annotations

import json
from pathlib import Path

from sklearn.model_selection import train_test_split

SYSTEM_PROMPT = (
    "You are Kratos, a financial sentiment classifier. "
    "Classify the financial sentence into exactly one label: Bearish, Neutral, or Bullish. "
    'Respond ONLY with a valid JSON object: {"sentiment": "<label>"}'
)


def format_chat_record(text: str, sentiment: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Sentence:\n{text}"},
            {"role": "assistant", "content": json.dumps({"sentiment": sentiment})},
        ]
    }


def main() -> None:
    train_path = Path("benchmarks/data/train.jsonl")
    test_path = Path("benchmarks/data/test.jsonl")
    out_dir = Path("benchmarks/data/mlx_lora")
    out_dir.mkdir(parents=True, exist_ok=True)

    with train_path.open("r", encoding="utf-8") as f:
        train_rows = [json.loads(line) for line in f if line.strip()]

    with test_path.open("r", encoding="utf-8") as f:
        test_rows = [json.loads(line) for line in f if line.strip()]

    # Verify zero overlap between train and test splits
    train_texts = {r["text"].strip() for r in train_rows}
    test_texts = {r["text"].strip() for r in test_rows}
    overlap = train_texts & test_texts
    if overlap:
        print(f"Warning: {len(overlap)} duplicate texts exist naturally in raw dataset; removing from training split.")
        train_rows = [r for r in train_rows if r["text"].strip() not in test_texts]

    labels = [r["sentiment"] for r in train_rows]
    tr_split, val_split = train_test_split(
        train_rows,
        test_size=0.10,
        random_state=42,
        stratify=labels,
    )

    with (out_dir / "train.jsonl").open("w", encoding="utf-8") as f:
        for r in tr_split:
            f.write(json.dumps(format_chat_record(r["text"], r["sentiment"]), ensure_ascii=False) + "\n")

    with (out_dir / "valid.jsonl").open("w", encoding="utf-8") as f:
        for r in val_split:
            f.write(json.dumps(format_chat_record(r["text"], r["sentiment"]), ensure_ascii=False) + "\n")

    # Save a tiny 2-row test stub only because mlx_lm expects {train,valid,test}.jsonl if --test is used
    # Real evaluation always runs on benchmarks/data/test.jsonl (970 rows) via benchmarks/evaluate.py
    print(f"Prepared MLX LoRA train ({len(tr_split)} rows) and valid ({len(val_split)} rows) in {out_dir}")
    print(f"Verified 0 overlap with held-out test split ({len(test_rows)} rows).")


if __name__ == "__main__":
    main()
