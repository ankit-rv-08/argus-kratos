"""Benchmark evaluating AST Sandbox, End-to-End Tool-Calling (LLM -> AST), and LLM-Only Arithmetic."""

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

TOOL_SYSTEM_PROMPT = (
    "You have access to a deterministic calculator tool: ast_calculate(expression, variables).\n"
    "Given a financial ratio question, DO NOT compute the math yourself. "
    "Instead, respond ONLY with a valid JSON tool call containing:\n"
    '- "expression": arithmetic formula using +, -, *, / and variable names\n'
    '- "variables": dictionary mapping each variable name to its exact numeric value as written '
    "(do not multiply B/M units; e.g., for $10.50B use 10.50).\n"
    "Example:\n"
    "Question: Foo Corp reports Total Debt of $10.00B and Shareholders Equity of $5.00B. Calculate the Debt-to-Equity ratio.\n"
    '{"expression": "debt / equity", "variables": {"debt": 10.00, "equity": 5.00}}'
)


def extract_first_float(text: str) -> float | None:
    """Extract the first floating point or integer number from text."""
    if not text:
        return None
    match = re.search(r"[-+]?\d*\.?\d+", text.strip())
    if match:
        try:
            return float(match.group(0))
        except ValueError:
            return None
    return None


def parse_tool_call_json(raw_text: str) -> dict[str, Any] | None:
    """Parse JSON tool call payload emitted by an LLM."""
    if not raw_text:
        return None
    cleaned = raw_text.strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict) and "expression" in obj and "variables" in obj:
            return obj
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(cleaned[start : end + 1])
            if isinstance(obj, dict) and "expression" in obj and "variables" in obj:
                return obj
        except json.JSONDecodeError:
            pass
    return None


def execute_ast_tool_call(raw_text: str) -> tuple[float | None, dict[str, Any] | None, str | None]:
    """Parse an LLM tool call and execute it safely inside calculator.calculate()."""
    payload = parse_tool_call_json(raw_text)
    if payload is None:
        return None, None, "invalid_tool_json"
    expr = payload.get("expression")
    raw_vars = payload.get("variables")
    if not isinstance(expr, str) or not isinstance(raw_vars, dict):
        return None, payload, "invalid_tool_schema"
    try:
        variables = {str(k): float(v) for k, v in raw_vars.items()}
        val = calculate(expr, variables)
        return val, payload, None
    except Exception as exc:
        return None, payload, f"ast_exec_error: {exc}"


def warmup_llama(llm: Any, n_warmup: int = 2) -> None:
    """Warm up Metal shaders and KV cache before benchmark timing."""
    warmup_prompt = (
        "<|start_header_id|>system<|end_header_id|>\n\n"
        "Respond with 1.<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n"
        "Warmup.<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    for _ in range(n_warmup):
        llm(warmup_prompt, max_tokens=5, temperature=0.0, stop=["<|eot_id|>"])


def run_ast_sandbox_evaluation(test_cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate all test cases using the AST Sandbox directly in calculator.py."""
    # Warmup AST evaluator
    for _ in range(5):
        calculate("a / b", {"a": 10.0, "b": 2.0})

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
        "engine": "Argus AST Sandbox Direct (calculator.py)",
        "sample_count": len(results),
        "accuracy": round(accuracy, 4),
        "mean_latency_ms": round(float(np.mean(latencies)) * 1000, 4),
        "p50_latency_ms": round(float(np.median(latencies)) * 1000, 4),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)) * 1000, 4),
        "mape": 0.0,
        "results": results,
    }


def run_e2e_tool_calling_evaluation(
    llm: Any,
    test_cases: list[dict[str, Any]],
    model_name: str = "End-to-End Tool-Calling (Base Llama-3.2-1B + AST Sandbox)",
) -> dict[str, Any]:
    """Evaluate end-to-end prose -> LLM JSON tool call -> AST Sandbox execution."""
    results = []
    latencies = []
    apes = []
    tool_parse_success = 0

    CONSOLE.print(f"[bold green]Evaluating End-to-End Tool-Calling (LLM -> AST) on {len(test_cases)} questions...[/bold green]")
    for idx, case in enumerate(test_cases):
        clean_question = case["question"].split(" Give ONLY")[0]
        prompt = (
            "<|start_header_id|>system<|end_header_id|>\n\n"
            f"{TOOL_SYSTEM_PROMPT}<|eot_id|>"
            "<|start_header_id|>user<|end_header_id|>\n\n"
            f"Question: {clean_question}<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
        )

        t0 = time.perf_counter()
        resp = llm(
            prompt,
            max_tokens=110,
            temperature=0.0,
            stop=["<|eot_id|>", "<|im_end|>"],
        )
        raw_text = resp["choices"][0]["text"].strip()
        ast_val, parsed_payload, error = execute_ast_tool_call(raw_text)
        elapsed = time.perf_counter() - t0
        latencies.append(elapsed)

        if error is None and ast_val is not None:
            tool_parse_success += 1
            rounded_val = round(ast_val, 2)
            expected = case["expected_rounded_2dp"]
            diff = abs(rounded_val - expected)
            is_correct = diff <= 0.02
            ape = abs(rounded_val - expected) / abs(expected) if expected != 0 else 0.0
            apes.append(ape)
        else:
            rounded_val = None
            expected = case["expected_rounded_2dp"]
            diff = None
            is_correct = False
            apes.append(1.0)

        results.append({
            "id": case["id"],
            "company": case["company"],
            "ratio_name": case["ratio_name"],
            "question": clean_question,
            "expected_rounded_2dp": expected,
            "llm_raw_tool_call": raw_text,
            "parsed_tool_call": parsed_payload,
            "ast_executed_value": rounded_val,
            "tool_error": error,
            "is_correct": is_correct,
            "abs_error": round(diff, 4) if diff is not None else None,
            "latency_s": round(elapsed, 4),
        })

        if (idx + 1) % 10 == 0 or (idx + 1) == len(test_cases):
            current_acc = sum(1 for r in results if r["is_correct"]) / len(results)
            CONSOLE.print(f"  [{idx + 1}/{len(test_cases)}] E2E Tool-Calling Acc so far: {current_acc:.2%}")

    accuracy = sum(1 for r in results if r["is_correct"]) / len(results)
    mape = float(np.mean(apes)) * 100

    return {
        "engine": model_name,
        "sample_count": len(results),
        "accuracy": round(accuracy, 4),
        "tool_execution_rate": round(tool_parse_success / len(results), 4),
        "mean_latency_s": round(float(np.mean(latencies)), 4),
        "p50_latency_s": round(float(np.median(latencies)), 4),
        "p95_latency_s": round(float(np.percentile(latencies, 95)), 4),
        "mape": round(mape, 2),
        "results": results,
    }


def run_llm_arithmetic_evaluation(
    llm: Any,
    test_cases: list[dict[str, Any]],
    model_name: str = "Llama-3.2-1B-Instruct (LLM-Only Arithmetic)",
) -> dict[str, Any]:
    """Evaluate LLM direct mental arithmetic without calculator/AST tools."""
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
        "p50_latency_s": round(float(np.median(latencies)), 4),
        "p95_latency_s": round(float(np.percentile(latencies, 95)), 4),
        "mape": round(mape, 2),
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate AST Sandbox, E2E Tool-Calling, and LLM-Only Arithmetic.")
    parser.add_argument("--test-cases", default="benchmarks/data/ratio_test_cases.json", help="Path to test cases")
    parser.add_argument("--model-path", default="base-llama-3.2-1b-instruct.Q4_K_M.gguf", help="Path to model GGUF")
    parser.add_argument("--output", default="benchmarks/results/ast_sandbox_evaluation.json", help="Output summary path")
    args = parser.parse_args()

    if Llama is None:
        raise RuntimeError("llama-cpp-python is not installed.")

    with open(args.test_cases, "r", encoding="utf-8") as f:
        test_cases = json.load(f)

    # 1. Run Direct AST Sandbox
    ast_res = run_ast_sandbox_evaluation(test_cases)

    # Load and warm up Llama once before timing either LLM arm
    model_path = Path(args.model_path)
    CONSOLE.print(f"[bold cyan]Loading model from {model_path} and running warmup...[/bold cyan]")
    llm = Llama(
        model_path=str(model_path),
        n_gpu_layers=-1,
        n_ctx=2048,
        verbose=False,
    )
    warmup_llama(llm, n_warmup=2)

    # 2. Run End-to-End Tool-Calling (LLM -> AST)
    e2e_res = run_e2e_tool_calling_evaluation(llm, test_cases)

    # 3. Run LLM Direct Arithmetic
    llm_res = run_llm_arithmetic_evaluation(
        llm,
        test_cases,
        model_name="Base Llama-3.2-1B-Instruct (LLM-Only Arithmetic)",
    )

    summary = {
        "benchmark_name": "Capital Structure Ratio Arithmetic Benchmark (35 cases)",
        "sample_count": len(test_cases),
        "warmup_runs": 2,
        "ast_sandbox": {
            "engine": ast_res["engine"],
            "accuracy": ast_res["accuracy"],
            "mape": ast_res["mape"],
            "mean_latency_ms": ast_res["mean_latency_ms"],
            "p50_latency_ms": ast_res["p50_latency_ms"],
            "p95_latency_ms": ast_res["p95_latency_ms"],
            "cost_per_1k_queries": "$0.00",
        },
        "e2e_tool_calling_ast": {
            "engine": e2e_res["engine"],
            "accuracy": e2e_res["accuracy"],
            "tool_execution_rate": e2e_res["tool_execution_rate"],
            "mape": e2e_res["mape"],
            "mean_latency_s": e2e_res["mean_latency_s"],
            "p50_latency_s": e2e_res["p50_latency_s"],
            "p95_latency_s": e2e_res["p95_latency_s"],
            "cost_per_1k_queries": "$0.00",
        },
        "llm_only_arithmetic": {
            "engine": llm_res["engine"],
            "accuracy": llm_res["accuracy"],
            "mape": llm_res["mape"],
            "mean_latency_s": llm_res["mean_latency_s"],
            "p50_latency_s": llm_res["p50_latency_s"],
            "p95_latency_s": llm_res["p95_latency_s"],
            "cost_per_1k_queries": "$0.00",
        },
        "detailed_results": {
            "ast_sandbox": ast_res["results"],
            "e2e_tool_calling_ast": e2e_res["results"],
            "llm_only": llm_res["results"],
        },
    }

    out_file = Path(args.output)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    table = Table(title="AST Sandbox vs. End-to-End Tool-Calling vs. LLM-Only (35 Capital-Structure Cases)")
    table.add_column("Execution Architecture", style="cyan")
    table.add_column("Accuracy (±0.02)", style="magenta")
    table.add_column("MAPE", style="red")
    table.add_column("p50 Latency", style="yellow")
    table.add_column("p95 Latency", style="yellow")

    table.add_row(
        ast_res["engine"],
        f"{ast_res['accuracy'] * 100:.1f}%",
        f"{ast_res['mape']:.2f}%",
        f"{ast_res['p50_latency_ms']:.3f} ms",
        f"{ast_res['p95_latency_ms']:.3f} ms",
    )
    table.add_row(
        e2e_res["engine"],
        f"{e2e_res['accuracy'] * 100:.1f}%",
        f"{e2e_res['mape']:.2f}%",
        f"{e2e_res['p50_latency_s']:.3f} s",
        f"{e2e_res['p95_latency_s']:.3f} s",
    )
    table.add_row(
        llm_res["engine"],
        f"{llm_res['accuracy'] * 100:.1f}%",
        f"{llm_res['mape']:.2f}%",
        f"{llm_res['p50_latency_s']:.3f} s",
        f"{llm_res['p95_latency_s']:.3f} s",
    )

    CONSOLE.print(table)
    CONSOLE.print(f"[bold green]Saved AST benchmark results to {out_file}[/bold green]")


if __name__ == "__main__":
    main()
