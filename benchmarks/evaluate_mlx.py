"""Evaluate Base Zero-Shot, Base Few-Shot, and PhraseBank QLoRA Fine-Tuned Llama-3.2-1B on full 970-row test split."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console
from rich.table import Table
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

try:
    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler
except ImportError:  # pragma: no cover
    mx = None
    generate = None
    load = None
    make_sampler = None

CONSOLE = Console()
VALID_SENTIMENTS = ["Bearish", "Neutral", "Bullish"]

SYSTEM_PROMPT = (
    "You are Kratos, a financial sentiment classifier. "
    "Classify the financial sentence into exactly one label: Bearish, Neutral, or Bullish. "
    'Respond ONLY with a valid JSON object: {"sentiment": "<label>"}'
)


def _map_label_token(token: str) -> str | None:
    cleaned = re.sub(r"[^a-z]", "", token.strip().lower())
    if cleaned in ("bearish", "negative", "bear"):
        return "Bearish"
    if cleaned in ("neutral",):
        return "Neutral"
    if cleaned in ("bullish", "positive", "bull"):
        return "Bullish"
    return None


def normalize_sentiment(raw: str) -> str:
    """Parse JSON or free-form sentiment text without defaulting unparseable outputs to any class."""
    if not raw:
        return "Unparseable"
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE | re.DOTALL).strip()

    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict) and "sentiment" in obj:
            mapped = _map_label_token(str(obj["sentiment"]))
            if mapped is not None:
                return mapped
    except Exception:
        pass

    match = re.search(r'"sentiment"\s*:\s*"([^"]+)"', cleaned, re.IGNORECASE)
    if match:
        mapped = _map_label_token(match.group(1))
        if mapped is not None:
            return mapped

    # Handle multi-word outputs ("The sentiment is Neutral.") and trailing punctuation
    tokens = re.findall(r"\b(bearish|neutral|bullish|negative|positive)\b", cleaned, flags=re.IGNORECASE)
    if len(tokens) == 1:
        mapped = _map_label_token(tokens[0])
        if mapped is not None:
            return mapped
    elif len(tokens) > 1:
        mapped = _map_label_token(tokens[-1])
        if mapped is not None:
            return mapped

    return "Unparseable"


def load_jsonl(path: Path | str, limit: int | None = None) -> list[dict[str, Any]]:
    records = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
                if limit and len(records) >= limit:
                    break
    return records


def select_few_shot_examples(train_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select 3 balanced exemplars strictly from the training split."""
    exemplars = []
    for sentiment in ["Neutral", "Bearish", "Bullish"]:
        for r in train_records:
            if r["sentiment"] == sentiment and 40 < len(r["text"]) < 160:
                exemplars.append(r)
                break
    return exemplars


def build_messages(text: str, mode: str, few_shot_examples: list[dict[str, Any]] | None) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if mode == "few_shot" and few_shot_examples:
        for ex in few_shot_examples:
            messages.append({"role": "user", "content": f"Sentence:\n{ex['text']}"})
            messages.append({"role": "assistant", "content": json.dumps({"sentiment": ex["sentiment"]})})
    messages.append({"role": "user", "content": f"Sentence:\n{text}"})
    return messages


def encode_prompt_ids(tokenizer: Any, messages: list[dict[str, str]]) -> list[int]:
    """Encode chat messages identically to mlx_lm ChatDataset (no duplicate BOS token)."""
    templated = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    if isinstance(templated, dict) or hasattr(templated, "get"):
        return list(templated["input_ids"])
    return list(templated)


def warmup_model(model: Any, tokenizer: Any, mode: str, few_shot_examples: list[dict[str, Any]] | None, n_warmup: int = 3) -> None:
    sampler = make_sampler(temp=0.0)
    msgs = build_messages("Operating profit increased by 12% in Q2.", mode, few_shot_examples)
    prompt_ids = encode_prompt_ids(tokenizer, msgs)
    CONSOLE.print(f"[dim]Running {n_warmup} warmup generations (discarded before timing)...[/dim]")
    for _ in range(n_warmup):
        generate(model, tokenizer, prompt=prompt_ids, max_tokens=16, sampler=sampler, verbose=False)


def verify_adapter_loaded(model: Any, adapter_path: str) -> None:
    """Confirm LoRA adapter layers are attached and contain non-zero weights."""
    last_q = model.model.layers[-1].self_attn.q_proj
    if not hasattr(last_q, "lora_a") or not hasattr(last_q, "lora_b"):
        raise RuntimeError(f"Adapter from {adapter_path} did not attach LoRALinear layers to model.")
    a_norm = float(mx.linalg.norm(last_q.lora_a))
    b_norm = float(mx.linalg.norm(last_q.lora_b))
    a_sample = [round(float(x), 5) for x in last_q.lora_a[0, :4].tolist()]
    b_sample = [round(float(x), 5) for x in last_q.lora_b[:4, 0].tolist()]
    if a_norm == 0.0 or b_norm == 0.0:
        raise RuntimeError(f"Adapter weights at {adapter_path} are zero!")
    CONSOLE.print(
        f"[green]Verified LoRA adapter loaded from {adapter_path}: "
        f"lora_a norm={a_norm:.4f} sample={a_sample}, lora_b norm={b_norm:.4f} sample={b_sample}[/green]"
    )


def evaluate_mlx_config(
    model_id: str,
    adapter_path: str | None,
    model_key: str,
    mode: str,
    test_records: list[dict[str, Any]],
    few_shot_examples: list[dict[str, Any]] | None,
    output_dir: Path,
) -> dict[str, Any]:
    CONSOLE.print(f"[bold cyan]Loading {model_id} (adapter={adapter_path})...[/bold cyan]")
    model, tokenizer = load(model_id, adapter_path=adapter_path)
    if adapter_path:
        verify_adapter_loaded(model, adapter_path)
    sampler = make_sampler(temp=0.0)

    warmup_model(model, tokenizer, mode, few_shot_examples, n_warmup=3)

    predictions = []
    y_true = []
    y_pred = []
    latencies = []
    token_counts = []

    CONSOLE.print(f"[bold green]Evaluating {model_key} ({mode}) on {len(test_records)} test samples...[/bold green]")
    t_all = time.perf_counter()

    for idx, sample in enumerate(test_records):
        msgs = build_messages(sample["text"], mode, few_shot_examples)
        prompt_ids = encode_prompt_ids(tokenizer, msgs)

        t0 = time.perf_counter()
        raw_output = generate(model, tokenizer, prompt=prompt_ids, max_tokens=18, sampler=sampler, verbose=False).strip()
        elapsed = time.perf_counter() - t0

        pred_label = normalize_sentiment(raw_output)
        n_tokens = len(tokenizer.encode(raw_output))

        y_true.append(sample["sentiment"])
        y_pred.append(pred_label)
        latencies.append(elapsed)
        token_counts.append(n_tokens)

        predictions.append({
            "id": sample["id"],
            "text": sample["text"],
            "true_sentiment": sample["sentiment"],
            "predicted_sentiment": pred_label,
            "raw_output": raw_output,
            "latency_seconds": round(elapsed, 4),
            "tokens": n_tokens,
            "is_correct": bool(pred_label == sample["sentiment"]),
        })

        if (idx + 1) % 100 == 0 or (idx + 1) == len(test_records):
            acc = accuracy_score(y_true, y_pred)
            mf1 = f1_score(y_true, y_pred, labels=VALID_SENTIMENTS, average="macro", zero_division=0)
            CONSOLE.print(f"  [{idx + 1}/{len(test_records)}] Acc={acc:.4f} | Macro-F1={mf1:.4f} | p50={np.median(latencies):.3f}s")

    total_time = time.perf_counter() - t_all
    accuracy = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=VALID_SENTIMENTS, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=VALID_SENTIMENTS, average="weighted", zero_division=0))
    report = classification_report(
        y_true, y_pred, labels=VALID_SENTIMENTS, target_names=VALID_SENTIMENTS, output_dict=True, zero_division=0
    )
    conf_matrix = confusion_matrix(y_true, y_pred, labels=VALID_SENTIMENTS).tolist()
    total_lat = sum(latencies)
    tok_per_sec = float(sum(token_counts) / total_lat) if total_lat > 0 else 0.0

    output_dir.mkdir(parents=True, exist_ok=True)
    pred_path = output_dir / f"{model_key}_{mode}_predictions.jsonl"
    with pred_path.open("w", encoding="utf-8") as f:
        for p in predictions:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    return {
        "model_key": model_key,
        "mode": mode,
        "base_model": model_id,
        "adapter_path": adapter_path,
        "sample_count": len(test_records),
        "warmup_runs": 3,
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "classification_report": report,
        "confusion_matrix": conf_matrix,
        "mean_latency_s": round(float(np.mean(latencies)), 4),
        "median_latency_s": round(float(np.median(latencies)), 4),
        "p95_latency_s": round(float(np.percentile(latencies, 95)), 4),
        "tokens_per_sec": round(tok_per_sec, 2),
        "total_time_s": round(total_time, 2),
        "cost_per_1k_queries": 0.00,
        "cost_note": "$0.00 (Local Apple Metal MLX execution)",
        "predictions_file": str(pred_path),
    }


def compute_majority_baseline(test_records: list[dict[str, Any]]) -> dict[str, Any]:
    y_true = [r["sentiment"] for r in test_records]
    counts = {c: y_true.count(c) for c in VALID_SENTIMENTS}
    maj = max(counts, key=counts.get)
    y_pred = [maj] * len(y_true)
    return {
        "model_key": "majority_class_baseline",
        "mode": f"always_{maj.lower()}",
        "sample_count": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=VALID_SENTIMENTS, average="macro", zero_division=0)), 4),
        "classification_report": classification_report(
            y_true, y_pred, labels=VALID_SENTIMENTS, target_names=VALID_SENTIMENTS, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=VALID_SENTIMENTS).tolist(),
        "cost_per_1k_queries": 0.00,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate all local MLX models on full Financial PhraseBank test split.")
    parser.add_argument("--model-id", default="mlx-community/Llama-3.2-1B-Instruct-4bit")
    parser.add_argument("--adapter-path", default="benchmarks/adapters/phrasebank_qlora")
    parser.add_argument("--test-file", default="benchmarks/data/test.jsonl")
    parser.add_argument("--train-file", default="benchmarks/data/train.jsonl")
    parser.add_argument("--output-dir", default="benchmarks/results")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["base_zero_shot", "base_few_shot", "qlora_finetuned"],
        choices=["base_zero_shot", "base_few_shot", "qlora_finetuned"],
    )
    args = parser.parse_args()

    test_records = load_jsonl(args.test_file, limit=args.limit)
    train_records = load_jsonl(args.train_file)
    few_shot_examples = select_few_shot_examples(train_records)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "majority_baseline": compute_majority_baseline(test_records),
    }

    if "base_zero_shot" in args.models:
        summary["base_zero_shot"] = evaluate_mlx_config(
            args.model_id, None, "base_llama_3.2_1b_4bit", "zero_shot", test_records, None, out_dir
        )

    if "base_few_shot" in args.models:
        summary["base_few_shot"] = evaluate_mlx_config(
            args.model_id, None, "base_llama_3.2_1b_4bit", "few_shot", test_records, few_shot_examples, out_dir
        )

    if "qlora_finetuned" in args.models:
        summary["qlora_finetuned"] = evaluate_mlx_config(
            args.model_id, args.adapter_path, "kratos_phrasebank_qlora", "zero_shot", test_records, None, out_dir
        )

    gemini_summary_path = out_dir / "gemini_flash_summary.json"
    if gemini_summary_path.is_file():
        summary["gemini_flash"] = json.loads(gemini_summary_path.read_text(encoding="utf-8"))

    summary_path = out_dir / "benchmark_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    table = Table(title=f"Argus-Kratos Full PhraseBank Evaluation ({len(test_records)} Test Samples)")
    table.add_column("Model / Configuration", style="cyan")
    table.add_column("Accuracy", style="magenta")
    table.add_column("Macro-F1", style="green")
    table.add_column("p50 / p95 Latency", style="yellow")
    table.add_column("tok/s", style="white")

    for k, v in summary.items():
        if "median_latency_s" in v:
            lat = f"{v['median_latency_s']:.3f}s / {v['p95_latency_s']:.3f}s"
            tps = f"{v['tokens_per_sec']:.1f}"
        else:
            lat = "—"
            tps = "—"
        table.add_row(
            f"{v['model_key']} ({v['mode']})",
            f"{v['accuracy'] * 100:.2f}%",
            f"{v['macro_f1']:.4f}",
            lat,
            tps,
        )

    CONSOLE.print(table)
    CONSOLE.print(f"[bold green]Saved full benchmark summary to {summary_path}[/bold green]")

    if "base_zero_shot" in summary and "qlora_finetuned" in summary and args.limit:
        b_path = Path(summary["base_zero_shot"]["predictions_file"])
        q_path = Path(summary["qlora_finetuned"]["predictions_file"])
        b_rows = load_jsonl(b_path)
        q_rows = load_jsonl(q_path)
        CONSOLE.print(f"\n[bold yellow]Side-by-Side Raw Outputs ({len(b_rows)} samples):[/bold yellow]")
        for i, (b, q) in enumerate(zip(b_rows, q_rows), 1):
            CONSOLE.print(
                f"[{i:02d}] Gold={b['true_sentiment']:7s} | Base={b['raw_output']!r} | QLoRA={q['raw_output']!r}"
            )


if __name__ == "__main__":
    main()
