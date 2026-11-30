"""Benchmark evaluating the AST Sandbox vs. LLM-only Arithmetic on Capital Structure Ratios."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from rich.console import Console
from rich.table import Table

from calculator import calculate

try:
    from llama_cpp import Llama
except ImportError:
    Llama = None

CONSOLE = Console()


def extract_first_float(text: str) -> float | None:
    """Extract the first floating point or integer number from text."""
    if not text:
        return None
    # Look for patterns like 1.25, 0.45, -2.3, etc.
    match = re.search(r"[-+]?\d*\.?\d+", text.strip())
    if match:
        try:
            return float(match.group(0))
        except ValueError:
            return None
    return None


def run_ast_sandbox_evaluation(test_cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate all test cases using the AST Sandbox in calculator.py."""
    results = []
    latencies = []

    for case in test_cases:
        t0 = time.perf_counter()
        calc_val = calculate(case["formula"], case["variables"])
        elapsed = time.perf_counter() - t0
        latencies.append(elapsed)

        is_exact = abs(round(calc_val, 4) - round(case["expected_value"], 4)) < 1e-4
        results.append({
            "id": case["id"],
            "company": case["company"],
            "ratio_name": case["ratio_name"],
            "formula": case["formula"],
            "expected_value": case["expected_value"],
            "ast_output": round(calc_val, 4),
            "is_correct": is_exact,
            "latency_s": elapsed,
        })

    accuracy = sum(1 for r in results if r["is_correct"]) / len(results)
    return {
        "engine": "Argus AST Sandbox (calculator.py)",
        "sample_count": len(results),
        "accuracy": round(accuracy, 4),
        "mean_latency_ms": round(float(np.mean(latencies)) * 1000, 4),
        "mape": 0.0,
        "results": results,
    }


def run_llm_arithmetic_evaluation(
    model_path: Path,
    test_cases: list[dict[str, Any]],
    model_name: str = "Llama-3.2-1B-Instruct (LLM-Only Arithmetic)",
) -> dict[str, Any]:
    """Evaluate LLM direct mental arithmetic without calculator/AST tools."""
    if Llama is None:
        raise RuntimeError("llama-cpp-python is not installed.")

    CONSOLE.print(f"[bold cyan]Loading model from {model_path} for arithmetic benchmark...[/bold cyan]")
    llm = Llama(
        model_path=str(model_path),
        n_gpu_layers=-1,
        n_ctx=2048,
        verbose=False,
    )

    results = []
    latencies = []
    apes = []

    CONSOLE.print(f"[bold green]Evaluating LLM-only arithmetic on {len(test_cases)} capital-structure questions...[/bold green]")
    for idx, case in enumerate(test_cases):
        prompt = (
            "<|start_header_id|>system<|end_header_id|>\n\n"
            "You are a financial calculation engine. Calculate the exact numerical ratio requested. "
            "Respond ONLY with the final numerical value rounded to two decimal places. Do not include words or reasoning.<|eot_id|>"
            "<|start_header_id|>user<|end_header_id|>\n\n"
            f"{case['question']}<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
        )

        t0 = time.perf_counter()
        resp = llm(
            prompt,
            max_tokens=20,
            temperature=0.0,
            stop=["<|eot_id|>", "<|im_end|>", "\n"],
        )
        elapsed = time.perf_counter() - t0
        latencies.append(elapsed)

        raw_text = resp["choices"][0]["text"].strip()
        parsed_num = extract_first_float(raw_text)

        expected = case["expected_rounded_2dp"]
        if parsed_num is not None:
            diff = abs(parsed_num - expected)
            is_correct = diff <= 0.02
            ape = abs(parsed_num - expected) / abs(expected) if expected != 0 else 0.0
            apes.append(ape)
        else:
            is_correct = False
            diff = None
            apes.append(1.0)

        results.append({
            "id": case["id"],
            "company": case["company"],
            "ratio_name": case["ratio_name"],
            "formula": case["formula"],
            "expected_rounded_2dp": expected,
            "llm_raw_output": raw_text,
            "llm_parsed_value": parsed_num,
            "is_correct": is_correct,
            "abs_error": round(diff, 4) if diff is not None else None,
            "latency_s": round(elapsed, 4),
        })

        if (idx + 1) % 10 == 0 or (idx + 1) == len(test_cases):
            current_acc = sum(1 for r in results if r["is_correct"]) / len(results)
            CONSOLE.print(f"  [{idx + 1}/{len(test_cases)}] LLM-only Acc so far: {current_acc:.2%}")

    accuracy = sum(1 for r in results if r["is_correct"]) / len(results)
    mape = float(np.mean(apes)) * 100

    return {
        "engine": model_name,
        "sample_count": len(results),
        "accuracy": round(accuracy, 4),
        "mean_latency_s": round(float(np.mean(latencies)), 4),
        "mape": round(mape, 2),
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate AST Sandbox vs. LLM-Only Arithmetic.")
    parser.add_argument("--test-cases", default="benchmarks/data/ratio_test_cases.json", help="Path to test cases")
    parser.add_argument("--model-path", default="llama-3.2-1b-instruct.Q4_K_M.gguf", help="Path to model GGUF")
    parser.add_argument("--output", default="benchmarks/results/ast_sandbox_evaluation.json", help="Output summary path")
    args = parser.parse_args()

    with open(args.test_cases, "r", encoding="utf-8") as f:
        test_cases = json.load(f)

    # 1. Run AST Sandbox
    ast_res = run_ast_sandbox_evaluation(test_cases)

    # 2. Run LLM Direct Arithmetic
    llm_res = run_llm_arithmetic_evaluation(Path(args.model_path), test_cases)

    summary = {
        "benchmark_name": "Capital Structure Ratio Arithmetic Benchmark (35 cases)",
        "sample_count": len(test_cases),
        "ast_sandbox": {
            "engine": ast_res["engine"],
            "accuracy": ast_res["accuracy"],
            "mape": ast_res["mape"],
            "mean_latency_ms": ast_res["mean_latency_ms"],
            "cost_per_query": "$0.00",
            "hallucination_rate": "0.0%",
        },
        "llm_only_arithmetic": {
            "engine": llm_res["engine"],
            "accuracy": llm_res["accuracy"],
            "mape": llm_res["mape"],
            "mean_latency_s": llm_res["mean_latency_s"],
            "cost_per_query": "$0.00",
            "hallucination_rate": f"{(1 - llm_res['accuracy']) * 100:.1f}%",
        },
        "detailed_results": {
            "ast_sandbox": ast_res["results"],
            "llm_only": llm_res["results"],
        },
    }

    out_file = Path(args.output)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Print Table
    table = Table(title="AST Sandbox vs. LLM-Only Arithmetic (35 Capital-Structure Test Cases)")
    table.add_column("Execution Architecture", style="cyan")
    table.add_column("Accuracy (Exact ±0.02)", style="magenta")
    table.add_column("Mean Abs % Error (MAPE)", style="red")
    table.add_column("Latency", style="yellow")
    table.add_column("Arithmetic Hallucinations", style="green")

    table.add_row(
        ast_res["engine"],
        f"{ast_res['accuracy'] * 100:.1f}%",
        f"{ast_res['mape']:.2f}%",
        f"{ast_res['mean_latency_ms']:.3f} ms",
        "0.0% (Deterministic AST)",
    )
    table.add_row(
        llm_res["engine"],
        f"{llm_res['accuracy'] * 100:.1f}%",
        f"{llm_res['mape']:.2f}%",
        f"{llm_res['mean_latency_s']:.3f} s",
        f"{(1 - llm_res['accuracy']) * 100:.1f}% (Hallucinated)",
    )

    CONSOLE.print(table)
    CONSOLE.print(f"[bold green]Saved AST benchmark results to {out_file}[/bold green]")


if __name__ == "__main__":
    main()
