"""Evaluate free-tier Gemini Flash on the full 970-sample Financial PhraseBank test split."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import requests
from rich.console import Console
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

CONSOLE = Console()
VALID_SENTIMENTS = ["Bearish", "Neutral", "Bullish"]

SYSTEM_PROMPT = (
    "You are Kratos, a financial sentiment classifier. "
    "Classify the financial sentence into exactly one label: Bearish, Neutral, or Bullish. "
    'Respond ONLY with a valid JSON object: {"sentiment": "<label>"}'
)


def load_gemini_key() -> str:
    key = os.getenv("GEMINI_API_KEY")
    if key and "your" not in key.lower():
        return key.strip()
    for env_path in [Path(".env"), Path("/Users/ankith/Projects/GraphAML/.env")]:
        if env_path.is_file():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                if line.startswith("GEMINI_API_KEY="):
                    val = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if val and "your" not in val.lower():
                        return val
    raise RuntimeError("No valid GEMINI_API_KEY found in environment or .env files.")


def normalize_sentiment(raw: str) -> str:
    if not raw:
        return "Unparseable"
    cleaned = raw.strip()
    # Strip markdown code fences if present
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        obj = json.loads(cleaned)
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

    match = re.search(r'"sentiment"\s*:\s*"([^"]+)"', cleaned, re.IGNORECASE)
    if match:
        s = match.group(1).strip().capitalize()
        if s in VALID_SENTIMENTS:
            return s
        if s in ("Positive", "Bull"):
            return "Bullish"
        if s in ("Negative", "Bear"):
            return "Bearish"

    lower = cleaned.lower()
    if "bearish" in lower or "negative" in lower:
        return "Bearish"
    if "bullish" in lower or "positive" in lower:
        return "Bullish"
    if "neutral" in lower:
        return "Neutral"
    return "Unparseable"


def call_gemini(
    session: requests.Session,
    api_key: str,
    model_name: str,
    sentence: str,
    max_retries: int = 8,
) -> tuple[str, float, dict[str, int]]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
    payload: dict[str, Any] = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"parts": [{"text": f"Sentence:\n{sentence}"}]}],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 64},
    }
    if "3.5-flash-lite" not in model_name:
        payload["generationConfig"]["thinkingConfig"] = {"thinkingBudget": 0}

    for attempt in range(max_retries):
        t0 = time.perf_counter()
        try:
            resp = session.post(url, json=payload, timeout=30)
            elapsed = time.perf_counter() - t0
            if resp.status_code == 200:
                data = resp.json()
                candidates = data.get("candidates", [])
                text = ""
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    if parts:
                        text = str(parts[0].get("text", "")).strip()
                usage = data.get("usageMetadata", {})
                tokens = {
                    "prompt_tokens": int(usage.get("promptTokenCount", 0)),
                    "completion_tokens": int(usage.get("candidatesTokenCount", 0)),
                }
                return text, elapsed, tokens

            if resp.status_code == 429:
                body = resp.text
                if "PerDay" in body and "PerMinute" not in body:
                    raise RuntimeError(f"Daily quota exhausted: {body[:500]}")
                delay = 15.0 * (attempt + 1)
                m = re.search(r"retry in (\d+(?:\.\d+)?)s", body, re.IGNORECASE)
                if m:
                    delay = max(float(m.group(1)) + 2.0, 5.0)
                CONSOLE.print(f"[yellow]429 rate limit, sleeping {delay:.1f}s (attempt {attempt + 1})...[/yellow]")
                time.sleep(delay)
                continue

            if resp.status_code in (500, 502, 503, 504):
                time.sleep(3.0 * (attempt + 1))
                continue

            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
        except requests.RequestException as exc:
            if attempt == max_retries - 1:
                raise
            CONSOLE.print(f"[yellow]Network error ({exc}), retrying...[/yellow]")
            time.sleep(3.0 * (attempt + 1))

    raise RuntimeError("Exceeded max_retries calling Gemini API")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Gemini Flash on Financial PhraseBank.")
    parser.add_argument("--test-file", default="benchmarks/data/test.jsonl")
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--output-dir", default="benchmarks/results")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--min-interval", type=float, default=4.15, help="Seconds between requests to respect 15 RPM free tier")
    args = parser.parse_args()

    api_key = load_gemini_key()
    with Path(args.test_file).open("r", encoding="utf-8") as f:
        test_records = [json.loads(line) for line in f if line.strip()]
    if args.limit:
        test_records = test_records[: args.limit]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "gemini_flash_predictions.jsonl"

    # Resume support
    existing: dict[int, dict[str, Any]] = {}
    if pred_path.is_file():
        with pred_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    existing[rec["id"]] = rec
        CONSOLE.print(f"[cyan]Resuming from {len(existing)} existing Gemini predictions in {pred_path}[/cyan]")

    session = requests.Session()

    # Warmup (3 calls, timings discarded)
    CONSOLE.print(f"[bold cyan]Warming up {args.model} (3 warmup requests, discarded)...[/bold cyan]")
    for w_idx in range(3):
        call_gemini(session, api_key, args.model, "Operating profit increased by 10%.")
        time.sleep(args.min_interval)

    with pred_path.open("a", encoding="utf-8") as out_f:
        for idx, sample in enumerate(test_records):
            if sample["id"] in existing:
                continue

            t_req_start = time.perf_counter()
            raw_text, api_latency, tok_info = call_gemini(session, api_key, args.model, sample["text"])
            pred_label = normalize_sentiment(raw_text)

            rec = {
                "id": sample["id"],
                "text": sample["text"],
                "true_sentiment": sample["sentiment"],
                "predicted_sentiment": pred_label,
                "raw_output": raw_text,
                "latency_seconds": round(api_latency, 4),
                "prompt_tokens": tok_info["prompt_tokens"],
                "completion_tokens": tok_info["completion_tokens"],
                "is_correct": bool(pred_label == sample["sentiment"]),
            }
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_f.flush()
            existing[sample["id"]] = rec

            if len(existing) % 25 == 0 or len(existing) == len(test_records):
                done_recs = [existing[r["id"]] for r in test_records if r["id"] in existing]
                acc = accuracy_score([r["true_sentiment"] for r in done_recs], [r["predicted_sentiment"] for r in done_recs])
                mf1 = f1_score(
                    [r["true_sentiment"] for r in done_recs],
                    [r["predicted_sentiment"] for r in done_recs],
                    labels=VALID_SENTIMENTS,
                    average="macro",
                    zero_division=0,
                )
                CONSOLE.print(f"  [{len(done_recs)}/{len(test_records)}] Acc={acc:.4f} | Macro-F1={mf1:.4f} | Last latency={api_latency:.3f}s")

            # Pace to respect free tier RPM without hammering 429s
            elapsed_wall = time.perf_counter() - t_req_start
            sleep_for = args.min_interval - elapsed_wall
            if sleep_for > 0 and idx < len(test_records) - 1:
                time.sleep(sleep_for)

    ordered = [existing[r["id"]] for r in test_records if r["id"] in existing]
    y_true = [r["true_sentiment"] for r in ordered]
    y_pred = [r["predicted_sentiment"] for r in ordered]
    latencies = [r["latency_seconds"] for r in ordered]
    comp_tokens = [r["completion_tokens"] for r in ordered]

    accuracy = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=VALID_SENTIMENTS, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=VALID_SENTIMENTS, average="weighted", zero_division=0))
    report = classification_report(
        y_true, y_pred, labels=VALID_SENTIMENTS, target_names=VALID_SENTIMENTS, output_dict=True, zero_division=0
    )
    conf_matrix = confusion_matrix(y_true, y_pred, labels=VALID_SENTIMENTS).tolist()
    total_lat = sum(latencies)
    tok_per_sec = float(sum(comp_tokens) / total_lat) if total_lat > 0 else 0.0

    summary = {
        "model_key": args.model,
        "mode": "zero_shot_free_tier",
        "sample_count": len(ordered),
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
        "cost_per_1k_queries": 0.00,
        "cost_note": "$0.00 (Gemini API Free Tier)",
        "predictions_file": str(pred_path),
    }

    summary_path = out_dir / "gemini_flash_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    CONSOLE.print(f"[bold green]Saved Gemini summary to {summary_path} (Acc={accuracy:.4f}, Macro-F1={macro_f1:.4f})[/bold green]")


if __name__ == "__main__":
    main()
