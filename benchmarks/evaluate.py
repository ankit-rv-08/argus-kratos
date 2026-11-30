"""Evaluation benchmark harness for Base Llama-3.2-1B, Few-Shot, and QLoRA Fine-Tune on Financial PhraseBank."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console
from rich.table import Table
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

try:
    from llama_cpp import Llama
except ImportError:
    Llama = None

CONSOLE = Console()

MODEL_PATHS = {
    "fine_tuned": Path("llama-3.2-1b-instruct.Q4_K_M.gguf"),
    "base": Path("base-llama-3.2-1b-instruct.Q4_K_M.gguf"),
}

VALID_SENTIMENTS = ["Bearish", "Neutral", "Bullish"]


def normalize_sentiment(raw: str) -> str:
    """Extract and normalize sentiment to Bearish, Neutral, or Bullish."""
    if not raw:
        return "Unparseable"

    # Try JSON extraction
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict) and "sentiment" in obj:
            s = str(obj["sentiment"]).strip().capitalize()
            if s in VALID_SENTIMENTS:
                return s
            if s in ("Positive", "Bull"):
                return "Bullish"
            if s in ("Negative", "Bear"):
                return "Bearish"
    except Exception:
        pass

    # Regex for JSON-like sentiment key
    match = re.search(r'"sentiment"\s*:\s*"([^"]+)"', raw, re.IGNORECASE)
    if match:
        s = match.group(1).strip().capitalize()
        if s in VALID_SENTIMENTS:
            return s
        if s in ("Positive", "Bull"):
            return "Bullish"
        if s in ("Negative", "Bear"):
            return "Bearish"

    # Text pattern matching
    clean = raw.strip()
    # Check for direct word matches
    lower = clean.lower()
    if "bullish" in lower or "positive" in lower:
        return "Bullish"
    if "bearish" in lower or "negative" in lower:
        return "Bearish"
    if "neutral" in lower:
        return "Neutral"

    return "Unparseable"


def build_prompt(
    text: str,
    mode: str = "zero_shot",
    few_shot_examples: list[dict[str, Any]] | None = None,
) -> str:
    """Build Llama-3 formatted prompt for zero-shot or few-shot."""
    sys_prompt = (
        "You are Kratos, an expert quantitative financial analyst. "
        "Analyze the financial context and classify its sentiment as Bearish, Neutral, or Bullish. "
        'Respond ONLY with a valid JSON object: {"sentiment": "Bullish"|"Bearish"|"Neutral", "risk_factor": "<short reason>"}'
    )

    if mode == "few_shot" and few_shot_examples:
        user_body = "Here are examples of financial sentiment classification:\n\n"
        for ex in few_shot_examples:
            user_body += (
                f"Context: {ex['text']}\n"
                f'{{"sentiment": "{ex["sentiment"]}", "risk_factor": "{ex["sentiment_label"].capitalize()} financial indicator"}}\n\n'
            )
        user_body += f"Now classify the following context:\nContext: {text}"
    else:
        user_body = f"Context:\n{text}"

    prompt = (
        "<|start_header_id|>system<|end_header_id|>\n\n"
        f"{sys_prompt}<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n"
        f"{user_body}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    return prompt


def load_dataset_split(path: Path | str, limit: int | None = None) -> list[dict[str, Any]]:
    records = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
                if limit and len(records) >= limit:
                    break
    return records


def select_few_shot_examples(train_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select 3 balanced exemplars from training data (1 Bearish, 1 Neutral, 1 Bullish)."""
    exemplars = []
    for sentiment in ["Bearish", "Neutral", "Bullish"]:
        for r in train_records:
            if r["sentiment"] == sentiment and 30 < len(r["text"]) < 180:
                exemplars.append(r)
                break
    return exemplars


def evaluate_model(
    model_key: str,
    model_path: Path,
    mode: str,
    test_records: list[dict[str, Any]],
    few_shot_examples: list[dict[str, Any]] | None = None,
    output_dir: Path = Path("benchmarks/results"),
) -> dict[str, Any]:
    if Llama is None:
        raise RuntimeError("llama-cpp-python is not installed.")

    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    CONSOLE.print(f"[bold cyan]Loading model {model_key} from {model_path}...[/bold cyan]")
    llm = Llama(
        model_path=str(model_path),
        n_gpu_layers=-1,
        n_ctx=2048,
        verbose=False,
    )

    predictions = []
    y_true = []
    y_pred = []
    latencies = []
    token_counts = []

    CONSOLE.print(f"[bold green]Evaluating {model_key} (mode={mode}) on {len(test_records)} samples...[/bold green]")
    start_all = time.perf_counter()

    for idx, sample in enumerate(test_records):
        prompt = build_prompt(
            sample["text"],
            mode=mode,
            few_shot_examples=few_shot_examples,
        )

        t0 = time.perf_counter()
        resp = llm(
            prompt,
            max_tokens=40,
            temperature=0.1,
            stop=["<|eot_id|>", "<|im_end|>", "\n\n"],
        )
        elapsed = time.perf_counter() - t0

        raw_output = resp["choices"][0]["text"].strip()
        parsed_sentiment = normalize_sentiment(raw_output)
        tokens = resp.get("usage", {}).get("completion_tokens", 0)

        y_true.append(sample["sentiment"])
        y_pred.append(parsed_sentiment)
        latencies.append(elapsed)
        token_counts.append(tokens)

        predictions.append({
            "id": sample["id"],
            "text": sample["text"],
            "true_sentiment": sample["sentiment"],
            "predicted_sentiment": parsed_sentiment,
            "raw_output": raw_output,
            "latency_seconds": round(elapsed, 4),
            "tokens": tokens,
            "is_correct": bool(parsed_sentiment == sample["sentiment"]),
        })

        if (idx + 1) % 50 == 0 or (idx + 1) == len(test_records):
            current_acc = accuracy_score(y_true, y_pred)
            CONSOLE.print(
                f"  [{idx + 1}/{len(test_records)}] "
                f"Acc so far: {current_acc:.4f} | "
                f"Avg latency: {np.mean(latencies):.3f}s"
            )

    total_time = time.perf_counter() - start_all
    accuracy = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=VALID_SENTIMENTS, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=VALID_SENTIMENTS, average="weighted", zero_division=0))
    report = classification_report(
        y_true,
        y_pred,
        labels=VALID_SENTIMENTS,
        target_names=VALID_SENTIMENTS,
        output_dict=True,
        zero_division=0,
    )
    conf_matrix = confusion_matrix(y_true, y_pred, labels=VALID_SENTIMENTS).tolist()

    avg_latency = float(np.mean(latencies))
    median_latency = float(np.median(latencies))
    p95_latency = float(np.percentile(latencies, 95))
    total_tokens = sum(token_counts)
    tokens_per_sec = float(total_tokens / sum(latencies)) if sum(latencies) > 0 else 0.0

    result = {
        "model_key": model_key,
        "mode": mode,
        "model_path": str(model_path),
        "sample_count": len(test_records),
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "classification_report": report,
        "confusion_matrix": conf_matrix,
        "mean_latency_s": round(avg_latency, 4),
        "median_latency_s": round(median_latency, 4),
        "p95_latency_s": round(p95_latency, 4),
        "tokens_per_sec": round(tokens_per_sec, 2),
        "total_time_s": round(total_time, 2),
        "cost_per_query": 0.00,
        "cost_note": "$0.00 (Local offline edge SLM execution)",
    }

    # Save predictions
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_file = output_dir / f"{model_key}_{mode}_predictions.jsonl"
    with pred_file.open("w", encoding="utf-8") as f:
        for p in predictions:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    result["predictions_file"] = str(pred_file)
    return result


def main():
    parser = argparse.ArgumentParser(description="Evaluate Argus-Kratos and Base models on Financial PhraseBank.")
    parser.add_argument("--test-file", default="benchmarks/data/test.jsonl", help="Path to test.jsonl")
    parser.add_argument("--train-file", default="benchmarks/data/train.jsonl", help="Path to train.jsonl")
    parser.add_argument("--output-dir", default="benchmarks/results", help="Directory to save benchmark results")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of test samples to evaluate")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["base_zero_shot", "base_few_shot", "fine_tuned"],
        choices=["base_zero_shot", "base_few_shot", "fine_tuned", "all"],
        help="Models to evaluate",
    )
    args = parser.parse_args()

    models_to_run = args.models
    if "all" in models_to_run:
        models_to_run = ["base_zero_shot", "base_few_shot", "fine_tuned"]

    test_records = load_dataset_split(args.test_file, limit=args.limit)
    train_records = load_dataset_split(args.train_file)
    few_shot_examples = select_few_shot_examples(train_records)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_results = {}

    for model_target in models_to_run:
        if model_target == "base_zero_shot":
            res = evaluate_model(
                model_key="base_llama_3.2_1b",
                model_path=MODEL_PATHS["base"],
                mode="zero_shot",
                test_records=test_records,
                output_dir=out_dir,
            )
            summary_results["base_zero_shot"] = res

        elif model_target == "base_few_shot":
            res = evaluate_model(
                model_key="base_llama_3.2_1b",
                model_path=MODEL_PATHS["base"],
                mode="few_shot",
                test_records=test_records,
                few_shot_examples=few_shot_examples,
                output_dir=out_dir,
            )
            summary_results["base_few_shot"] = res

        elif model_target == "fine_tuned":
            res = evaluate_model(
                model_key="kratos_qlora_finetune",
                model_path=MODEL_PATHS["fine_tuned"],
                mode="zero_shot",
                test_records=test_records,
                output_dir=out_dir,
            )
            summary_results["fine_tuned"] = res

    # Check for Hosted Model (API keys)
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("ANTHROPIC_API_KEY") or os.getenv("GROQ_API_KEY")
    if not api_key or "your_" in api_key.lower():
        summary_results["hosted_model"] = {
            "status": "TODO",
            "reason": "No live cloud hosted API key configured in environment (OPENAI_API_KEY / ANTHROPIC_API_KEY / GROQ_API_KEY).",
            "accuracy": None,
            "macro_f1": None,
            "mean_latency_s": None,
            "cost_per_query": None,
            "note": "TODO: Run benchmark with a valid API key once supplied.",
        }

    # Save summary
    summary_path = out_dir / "benchmark_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary_results, f, indent=2)

    # Print Rich Summary Table
    table = Table(title="Argus-Kratos Financial PhraseBank Evaluation Summary")
    table.add_column("Model / Configuration", style="cyan", no_wrap=True)
    table.add_column("Accuracy", style="magenta")
    table.add_column("Macro-F1", style="green")
    table.add_column("Latency (Mean)", style="yellow")
    table.add_column("Cost / Query", style="white")

    for k, v in summary_results.items():
        if v.get("status") == "TODO":
            table.add_row(k, "[yellow]TODO (No API Key)[/yellow]", "[yellow]TODO[/yellow]", "[yellow]TODO[/yellow]", "[yellow]TODO[/yellow]")
        else:
            table.add_row(
                f"{v['model_key']} ({v['mode']})",
                f"{v['accuracy'] * 100:.2f}%",
                f"{v['macro_f1']:.4f}",
                f"{v['mean_latency_s']:.3f}s ({v['tokens_per_sec']:.1f} tok/s)",
                f"${v['cost_per_query']:.2f}",
            )

    CONSOLE.print(table)
    CONSOLE.print(f"[bold green]Full benchmark results saved to {summary_path}[/bold green]")


if __name__ == "__main__":
    main()
