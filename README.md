# Argus-Kratos: Autonomous Financial Intelligence Engine

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)](https://python.org)
[![Apple Metal](https://img.shields.io/badge/Hardware_Accel-Apple_Metal_(MPS)-silver?logo=apple&logoColor=white)](https://developer.apple.com/metal/)
[![Model](https://img.shields.io/badge/Model-Llama--3.2--1B--Instruct-purple?logo=meta)](https://huggingface.co/meta-llama)
[![Quantization](https://img.shields.io/badge/Quantization-Q4__K__M_GGUF-brightgreen)](https://github.com/ggerganov/llama.cpp)
[![Weights & Biases](https://img.shields.io/badge/MLOps-Weights_&_Biases-orange?logo=weightsandbiases&logoColor=white)](https://wandb.ai/ankith8804-sforger/huggingface)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Argus-Kratos is a hybrid, edge-accelerated financial intelligence platform. It pairs an autonomous research orchestrator (**Argus**) with a domain-specialized, fine-tuned Small Language Model (**Kratos**) executed directly on Apple Silicon unified memory.

Financial analysis requires zero tolerance for mathematical hallucinations, while market sentiment extraction demands nuanced qualitative reasoning. Argus-Kratos resolves this duality by decoupling arithmetic into an isolated **AST (Abstract Syntax Tree)** execution sandbox while offloading risk vector classification to an on-device, 4-bit quantized edge SLM.

> **Key Finding / Resume Highlight:**
> Demonstrated that 3-shot in-context learning (`60.72%` accuracy, `0.5775` Macro-F1) outperforms both zero-shot (`28.25%` acc, `0.1477` Macro-F1), PhraseBank QLoRA fine-tuning (`28.04%` acc, `0.1466` Macro-F1), and the naive majority baseline (`59.38%` acc, `0.2484` Macro-F1) on out-of-domain/formal financial text, while an end-to-end AST tool-calling pipeline achieves `54.3%` accuracy (`0.00` median absolute error) vs. `5.7%` accuracy (`2.00` median absolute error) for LLM-only math.

---

## System Architecture

```mermaid
flowchart TD
    User([User / Browser]) <-->|HTTP / Real-Time JSON| UI[Argus Glassmorphic UI<br/>Split-Screen Observability]
    UI <-->|REST API /api/dossier?ticker=XYZ| Backend[Argus Core Orchestrator<br/>app.py]

    subgraph Deterministic_Pipeline [Deterministic Math & Ingestion Engine]
        Backend -->|Ticker Ingestion| Ingestion[tools.py<br/>SEC EDGAR & Financial Statements]
        Ingestion -->|Sanitized Math AST| AST[calculator.py<br/>Isolated AST Parser]
        AST -->|Derived Ratios| Synthesis[Capital Matrix & Ratio Synthesis]
    end

    subgraph Edge_ML_Runtime [Edge SLM Inference Engine]
        Backend -->|Live News Extraction| News[Market Headlines Feed]
        News -->|Batched Context Prompts| Kratos[tools.py / kratos_cli.py]
        Kratos -->|Metal Performance Shaders| Metal[(Apple Silicon Unified Memory<br/>Llama-3.2-1B Q4_K_M GGUF)]
        Metal -->|Sub-1.5s Token Classification| Sentiment[Bullish / Bearish / Neutral Risk Vectors]
    end

    Synthesis --> Aggregator[Dossier Compiler]
    Sentiment --> Aggregator
    Aggregator -->|Synthesized Intelligence| UI
```

---

## Key Engineering Highlights

### 1. On-Device Edge ML Inference (Kratos Engine)
* **Domain Adaptation & Class-Imbalance Findings:** Evaluated across the full 970-row held-out Financial PhraseBank test split (after 3 warmup passes), the 3-shot base model (`60.72%` accuracy, `0.5775` Macro-F1) outperformed both the PhraseBank QLoRA fine-tune (`28.04%` accuracy, `0.1466` Macro-F1) and the zero-shot base model (`28.25%` accuracy, `0.1477` Macro-F1), as well as the naive majority baseline (`59.38%` accuracy, `0.2484` Macro-F1). Both zero-shot models collapsed to predicting `"Bullish"` on nearly all inputs (`969/970` and `964/970`) due to class imbalance and subword tokenization bias in 1B JSON generation. We recommend few-shot prompting over fine-tuning for small models on out-of-domain financial text.
* **4-bit Quantization:** Quantized `Llama-3.2-1B-Instruct` 4-bit weights (MLX 4-bit & `Q4_K_M` GGUF, ~713–800 MB footprint).
* **Apple Silicon Metal Acceleration:** Executes locally on Apple Silicon unified memory via Metal Performance Shaders (`mlx-lm` / `llama-cpp-python`), operating completely offline with zero data egress and `$0.00` API cost.

### 2. Hallucination-Proof Financial Mathematics (Argus Core)
* Language models routinely hallucinate arithmetic when parsing complex financial statements.
* All financial health ratios (Debt-to-Equity, Net Margin, ROE/ROIC) are evaluated through an isolated **Abstract Syntax Tree (AST) evaluator** (`calculator.py`) that strictly permits arithmetic operations and rejects unsafe `eval()` executions.

### 3. Dynamic Multi-Ticker Ingestion
* Queries SEC EDGAR company facts and market news dynamically for any valid global ticker (e.g., `NVDA`, `AAPL`, `TSLA`, `MSFT`).
* Automatically retrieves real-time pricing, balance sheet assets/liabilities, and trailing news items, routing text through the edge SLM for risk vector scoring.

### 4. Split-Screen Observability Interface & Rich CLI
* **Web Dashboard:** Obsidian dark-mode UI (`#090a0f` canvas, glassmorphic backdrop filters, tabular-numeral typography) showing live agent traces alongside executive dossiers.
* **Terminal CLI:** Real-time token streaming and Rich hardware telemetry table providing instant visibility into local MPS latency and memory pressure.

---

## Empirical Model Evaluation & Benchmarks

All local models were evaluated on the full **970-row held-out Financial PhraseBank test split** (`benchmarks/data/test.jsonl`, verified zero overlap with training data) and the **35-case Capital-Structure AST Benchmark** on Apple Silicon unified memory (`Apple A18 Pro`, Metal GPU). Every model was warmed up with **3 warmup inference passes** (discarded before timing). All raw outputs and metrics are saved in `benchmarks/results/`.

### 1. Financial Sentiment Benchmark (Financial PhraseBank — 970 Test Rows)

| Model / Configuration | Scope | Accuracy | Macro-F1 | F1 (Bearish) | F1 (Neutral) | F1 (Bullish) | p50 Latency | p95 Latency | Throughput | Cost / 1k Queries |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Naive Majority Class Baseline** (`Always Neutral`) | 970/970 | 59.38% | 0.2484 | 0.0000 | 0.7451 | 0.0000 | — | — | — | **$0.00** |
| **Base Llama-3.2-1B** (Zero-Shot, 4-bit MLX) | 970/970 | 28.25% | 0.1477 | 0.0000 | 0.0035 | 0.4396 | **0.428 s** | **0.602 s** | **22.2 tok/s** | **$0.00** |
| **Base Llama-3.2-1B** (Few-Shot, 3 Exemplars, 4-bit MLX) | 970/970 | **60.72%** | **0.5775** | **0.5222** | **0.6531** | **0.5572** | 0.807 s | 0.984 s | 11.4 tok/s | **$0.00** |
| **Kratos PhraseBank QLoRA Fine-Tune** (Zero-Shot, 4-bit MLX) | 970/970 | 28.04% | 0.1466 | 0.0000 | 0.0000 | 0.4398 | 0.550 s | 0.832 s | 18.2 tok/s | **$0.00** |
| **Hosted Cloud Model** — Gemini 3.5 Flash-Lite (`gemini-3.5-flash-lite`) | 450/970* | **82.67%** | **0.8353** | **0.8788** | **0.8354** | **0.7918** | 1.076 s | 4.487 s | 5.0 tok/s | **$0.00** *(Free Tier)* |

*\*Hosted Model Status: Gemini 3.5 Flash-Lite (450/970 rows evaluated; 82.67% Accuracy, 0.8353 Macro-F1. Evaluation halted due to free-tier 500 RPD quota limit.)*

*Note: We did not mix providers. The hosted model was evaluated on 450 rows before the API quota was exhausted. The local models were evaluated on the full 970-row test set.*

> **Evaluation Findings & Majority Baseline Analysis:**
> * **Few-Shot Beats Majority Baseline & Zero-Shot:** On the 970-row test split (`59.38%` Neutral, `28.14%` Bullish, `12.47%` Bearish), the naive majority-class baseline (`Always Neutral`) achieves `59.38%` accuracy and `0.2484` Macro-F1. Base `Llama-3.2-1B` with 3-shot in-context exemplars reached **60.72% accuracy** and **0.5775 Macro-F1** (+0.3291 Macro-F1 over the majority baseline). The few-shot base model outperformed both the fine-tune and the zero-shot base model. We recommend few-shot prompting over fine-tuning for small models on out-of-domain financial text.
> * **Why Both Zero-Shot Models Collapsed (`28.25%` / `28.04%`):** Even when retrained for 1 full epoch directly on the PhraseBank `train.jsonl` split (`--mask-prompt`, validation loss `0.786 -> 0.123`), 7 of 8 assistant tokens in `{"sentiment": "<label>"}` are fixed JSON boilerplate, while `"Bullish"` starts with subword `'B'` (`0.79` next-token probability vs. `0.10` for `Neutral` and `0.10` for `Bear`). As a result, both zero-shot models emitted `"Bullish"` on nearly all test rows (`969/970` and `964/970`), scoring ~31 percentage points below the `59.38%` majority baseline.
> * **Local Metal vs. Cloud Latency:** All local numbers (`0.428 s`–`0.807 s` p50) were measured directly on Apple Metal (MPS) unified memory after 3 warmup passes, whereas Gemini 3.5 Flash-Lite (`1.076 s` p50, `4.487 s` p95) reflects over-the-wire HTTPS inference on Google's free tier.

---

### 2. Raw Generation Comparison (Test Split Samples)

Comparing raw outputs across Base Zero-Shot, Base Few-Shot (3 exemplars), and the PhraseBank QLoRA Fine-Tune on identical test sentences:

| # | Ground Truth | Context Excerpt | Base Zero-Shot | Base Few-Shot (3-Shot) | PhraseBank QLoRA Fine-Tune |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | Neutral | *"Following the payment made in April, the company has EUR 23.0M in loans..."* | `{"sentiment": "Bullish"}` | `{"sentiment": "Neutral"}` | `{"sentiment": "Bullish"}` |
| **2** | Neutral | *"The share subscription period for C options will commence on 1 Sept..."* | `{"sentiment": "Bullish"}` | `{"sentiment": "Neutral"}` | `{"sentiment": "Bullish"}` |
| **3** | Neutral | *"Aspocomp intends to set up a plant to manufacture printed circuit boards..."* | `{"sentiment": "Bullish"}` | `{"sentiment": "Bullish"}` | `{"sentiment": "Bullish"}` |
| **4** | Bullish | *"Finnish Rautaruukki has been awarded a contract to supply and install..."* | `{"sentiment": "Bullish"}` | `{"sentiment": "Neutral"}` | `{"sentiment": "Bullish"}` |
| **5** | Bearish | *"Finnish Bank of Åland reports operating profit fell to EUR 4.9 mn..."* | `{"sentiment": "Bullish"}` | `{"sentiment": "Neutral"}` | `{"sentiment": "Bullish"}` |

---

### 3. Confusion Matrices (Full 970-Row Test Split & 450-Row Gemini Subset)

#### Base Llama-3.2-1B (Zero-Shot, 970 rows)
```text
                  Predicted Bearish   Predicted Neutral   Predicted Bullish
Actual Bearish            0                   0                 121
Actual Neutral            0                   1                 575
Actual Bullish            0                   0                 273
```

#### Base Llama-3.2-1B (Few-Shot, 3 Exemplars, 970 rows)
```text
                  Predicted Bearish   Predicted Neutral   Predicted Bullish
Actual Bearish           47                  68                   6
Actual Neutral           11                 352                 213
Actual Bullish            1                  82                 190
```
*Few-shot prompting yields genuine 3-class separation: Bearish F1 = **0.5222** (`79.7%` precision), Neutral F1 = **0.6531**, Bullish F1 = **0.5572** (`Macro-F1 = 0.5775`).*

#### Kratos PhraseBank QLoRA Fine-Tune (Zero-Shot, 970 rows)
```text
                  Predicted Bearish   Predicted Neutral   Predicted Bullish   Unparseable
Actual Bearish            0                   0                 121                 0
Actual Neutral            0                   0                 571                 5
Actual Bullish            0                   0                 272                 1
```

#### Gemini 3.5 Flash-Lite (Free Tier, 450/970 rows before 500 RPD quota limit)
```text
                  Predicted Bearish   Predicted Neutral   Predicted Bullish   Unparseable
Actual Bearish           58                   3                   0                 0
Actual Neutral           13                 198                  41                 1
Actual Bullish            0                  20                 116                 0
```

---

### 4. Qualitative Failure Case Analysis (970-Row Evaluation)

| Case ID & Financial Headline | Ground Truth | Few-Shot Predicted | Primary Root Cause |
| :--- | :--- | :--- | :--- |
| **#478: Forward Capex Plans**<br/>*"Aspocomp intends to set up a plant to manufacture printed circuit boards with an investment of Rs310 crore."* | **Neutral** | **Bullish** | Model equates capital expenditure expansion plans with positive revenue growth, whereas PhraseBank annotates unconfirmed capex announcements as Neutral. |
| **#810: Infrastructure Contract Award**<br/>*"Finnish Rautaruukki has been awarded a contract to supply and install steel superstructures for the Partihallsförbindelsen bridge..."* | **Bullish** | **Neutral** | Absence of explicit financial figures (revenue/margin numbers) causes the 1B few-shot model to treat the contract announcement as purely factual/Neutral. |
| **#4648: Comparative Profit Contraction**<br/>*"Finnish Bank of Åland reports its operating profit fell to EUR 4.9 mn in Q3 2007 from EUR 5.6 mn in Q3 2006."* | **Bearish** | **Neutral** | Competing positive anchor (*"operating profit"*) vs. comparative decrement (*"fell to ... from ..."*) causes the 1B model to hedge toward Neutral. |
| **#1293: Divergent Peer Movements**<br/>*"Neste Oil extended yesterday's gains and put on 0.49 pct to 22.72 eur, while utility Fortum shed 1.14 pct to 20.76 eur."* | **Neutral** | **Bullish** | Mixed cross-ticker performance (`+0.49%` vs. `-1.14%`) results in Neutral human annotation, while the model keys on the opening positive gain clause. |

---

### 5. Eliminating Arithmetic Hallucinations with Deterministic AST

To demonstrate why financial AI requires tool-calling architectures, we benchmarked Base `Llama-3.2-1B-Instruct` end-to-end on 35 capital-structure ratio questions (after 2 warmup passes): comparing **End-to-End Tool-Calling** (where the model reads the prose, chooses the arithmetic formula and variables as a JSON tool call, and executes it inside `calculator.py`) against **LLM-Only Arithmetic** (mental math without tools).

| Execution Engine | Exact Accuracy (±0.02) | Median Absolute Error | Valid Tool Execution | p50 Latency | p95 Latency |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **End-to-End Tool-Calling (`Base Llama-3.2-1B` → AST Sandbox)** | **54.3%** *(19/35)* | **0.00** | 65.7% *(23/35)* | 1.584 s | 2.079 s |
| **Base Llama-3.2-1B-Instruct (LLM-Only Arithmetic)** | **5.7%** *(2/35)* | **2.00** | — | **0.296 s** | **0.781 s** |

*Note: Direct AST execution (`calculator.py`) on known variables adds ~0.005 ms p50 latency and guarantees deterministic arithmetic once valid arguments are passed; end-to-end accuracy is bounded by the 1B model's tool-call formatting and parameter extraction.*

#### End-to-End Tool-Calling Failure Breakdown (16 Failed Cases)

All 16 failures from the 35-case end-to-end tool-calling run fall into three explicit categories: **Wrong Variable** (12 cases: spaces or mismatched keys rejected by the Python AST `Name` parser), **Wrong Scale** (2 cases: dropped/misread billion-to-unit zeros), and **Wrong Formula** (2 cases: omitted grouping parentheses in Quick Ratio):

| ID | Ratio | Failure Type | Expected | AST Got | Raw Model JSON Tool Call |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **2** | Debt-to-Equity | Wrong Scale | 0.50 | 4.98 | `{"expression": "debt / equity", "variables": {"debt": 1420000000, "equity": 285000000}}` |
| **11** | ROIC | Wrong Variable | 0.30 | *Syntax Error* | `{"expression": "operating income / shareholders equity", "variables": {"operating income": 7.35, "shareholders equity": 24.50}}` |
| **12** | ROIC | Wrong Variable | 0.14 | *Syntax Error* | `{"expression": "operating income / equity", "variables": {"operating income": 2.10, "equity": 15.00}}` |
| **13** | ROIC | Wrong Variable | 0.30 | *Syntax Error* | `{"expression": "operating income / equity", "variables": {"operating income": 11.40, "equity": 38.00}}` |
| **14** | ROIC | Wrong Variable | 0.22 | *Syntax Error* | `{"expression": "operating income / equity", "variables": {"operating income": 4620, "equity": 2100}}` |
| **15** | Interest Coverage | Wrong Variable | 6.00 | *Syntax Error* | `{"expression": "EBIT / Interest Expense", "variables": {"EBIT": 16.50, "Interest Expense": 2.75}}` |
| **16** | Interest Coverage | Wrong Variable | 3.00 | *Syntax Error* | `{"expression": "EBIT / Interest Expense", "variables": {"EBIT": 5.40, "Interest Expense": 1.80}}` |
| **17** | Interest Coverage | Wrong Variable | 2.71 | *Syntax Error* | `{"expression": "EBIT / Interest Expense", "variables": {"EBIT": 9.20, "Interest Expense": 3.40}}` |
| **18** | Interest Coverage | Wrong Variable | 5.50 | *Syntax Error* | `{"expression": "EBIT / Interest Expense", "variables": {"EBIT": 3.85, "Interest Expense": 0.70}}` |
| **20** | Current Ratio | Wrong Scale | 3.00 | 3.03 | `{"expression": "assets / liabilities", "variables": {"assets": 246000000, "liabilities": 81200000}}` |
| **23** | Quick Ratio | Wrong Formula | 1.25 | 21.88 | `{"expression": "current_assets - inventory / current_liabilities", "variables": {"current_assets": 22.50, "inventory": 7.50, "current_liabilities": 12.00}}` |
| **24** | Quick Ratio | Wrong Variable | 1.17 | *Syntax Error* | `{"expression": "Assets - Inventory / Current Liabilities", "variables": {"Assets": "15.60", "Inventory": "6.20", "Current Liabilities": "8.00"}}` |
| **25** | Quick Ratio | Wrong Formula | 1.08 | 33.19 | `{"expression": "assets - inventory / liabilities", "variables": {"assets": "34.00", "inventory": "14.50", "liabilities": "18.00"}}` |
| **31** | Operating Margin | Wrong Variable | 0.30 | *Syntax Error* | `{"expression": "operating income / revenue", "variables": {"operating income": 9.60, "revenue": 32.00}}` |
| **32** | Operating Margin | Wrong Variable | 0.20 | *Syntax Error* | `{"expression": "operating income / revenue", "variables": {"operating income": 4.80, "revenue": 24.00}}` |
| **33** | Return on Assets | Wrong Variable | 0.10 | *Syntax Error* | `{"expression": "Global Payments Net Income / Total Assets", "variables": {"net_income": 4.20, "total_assets": 42.00}}` |

---

### 6. Edge Hardware Telemetry (Local Apple Metal MPS)

| Metric | Target / Measurement | Technical Notes |
| :--- | :--- | :--- |
| **Base Architecture** | `Llama-3.2-1B-Instruct` | LoRA target modules: `q, k, v, o, gate, up, down` |
| **Precision / Format** | 4-bit `Q4_K_M` GGUF | Medium 4-bit quantization via Unsloth/llama.cpp |
| **Unified Memory Footprint** | ~1.84 GB | Peak allocation during 2048-token context window |
| **Peak Generation Speed** | **24.0 - 45.2 tok/s** | Metal Performance Shaders (MPS) |
| **Mean Completion Latency** | **0.77 - 1.00 s** | Local completion latency per sentiment evaluation |
| **API Cost per Query** | **$0.00** | 100% offline, privacy-preserving edge execution |

---

## Terminal Telemetry Showcase

```text
KRATOS edge inference runtime v1.0.0
target: apple-metal (MPS) | quant: q4_k_m
✓ Model mapped to unified memory in 0.42s

TOKEN STREAM (LOCAL GPU)
{"ticker": "NVDA", "sentiment": "Bullish", "risk_factor": "Export controls"}

┏━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ Metric           ┃ Value                           ┃
┡━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│ Tokens Generated │ 68                              │
│ Inference Speed  │ 45.2 tok/s                      │
│ Inference Latency│ 1.50 s                          │
│ Compute Hardware │ Apple Metal Performance Shaders │
│ API Overhead     │ $0.00 (Offline)                 │
└──────────────────┴─────────────────────────────────┘
```

---

## Repository Structure

```text
argus-kratos/
├── app.py                 # Core Flask backend & API routing (/api/dossier)
├── agent.py               # ReAct agent loop with self-correction capabilities
├── tools.py               # Dynamic ticker ingestion & Kratos inference bridge
├── calculator.py          # Sandboxed AST-based mathematical evaluation
├── kratos_cli.py          # Rich terminal-based edge inference & telemetry
├── inference.py           # Shared Llama Metal inference pipeline
├── benchmarks/            # Benchmark scripts, data splits & empirical results
│   ├── data/              # Stratified train/test splits (Financial PhraseBank)
│   ├── results/           # Raw prediction logs & benchmark_summary.json
│   ├── prepare_data.py    # Stratified dataset preparation script
│   └── evaluate.py        # Automated multi-model evaluation harness
├── llama-3.2-1b-instruct.Q4_K_M.gguf # Fine-tuned Kratos weights (Apple Metal)
├── web/
│   ├── index.html         # Split-screen financial intelligence workspace
│   ├── styles.css         # Glassmorphic obsidian styling & layout
│   └── app.js             # Reactive client engine & real-time search
├── requirements.txt       # Production dependencies
└── README.md
```

---

## Quickstart Guide

### Prerequisites
* macOS with Apple Silicon (M1/M2/M3/M4) for native Metal acceleration.
* Python 3.10 or 3.11.

### 1. Clone & Setup Environment
```bash
git clone https://github.com/ankit-rv-08/argus-kratos.git
cd argus-kratos

python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies with Metal Support
```bash
# Install llama-cpp-python compiled with Apple Metal support
CMAKE_ARGS="-DGGML_METAL=on" pip install llama-cpp-python

# Install application dependencies
pip install -r requirements.txt
```

### 3. Model Weights
Place your quantized weights (`llama-3.2-1b-instruct.Q4_K_M.gguf`) in the repository root directory.

### 4. Launch the Web Interface
```bash
python app.py
```
Open **`http://127.0.0.1:8080`** in your browser. Enter any ticker symbol (e.g., `AAPL`, `NVDA`, `TSLA`) in the search bar to run dynamic analysis.

### 5. Run the Terminal Telemetry CLI
In a separate terminal window:
```bash
source venv/bin/activate
python kratos_cli.py
```

### 6. Run Evaluation Benchmarks
Run the empirical benchmark evaluation on the full 970-row Financial PhraseBank test split:
```bash
# 1. Prepare dataset split (3,876 train / 970 held-out test)
python benchmarks/prepare_data.py
python benchmarks/prepare_lora_data.py

# 2. Evaluate Base Zero-Shot, Base Few-Shot, and PhraseBank QLoRA on all 970 rows
python benchmarks/evaluate_mlx.py --models base_zero_shot base_few_shot qlora_finetuned

# 3. Evaluate Free-Tier Gemini 3.5 Flash-Lite
python benchmarks/evaluate_gemini.py

# 4. Evaluate End-to-End Tool-Calling vs. LLM-Only Arithmetic (35 ratio cases)
python benchmarks/evaluate_ast.py
```

---

## Training Provenance & MLOps

* **Dataset Lineage:** Both the initial exploratory GGUF (`zeroshot/twitter-financial-news-sentiment`) and the controlled PhraseBank QLoRA retrain (`benchmarks/data/mlx_lora/train.jsonl`, 3,486 train + 388 valid rows) are strictly isolated from the 970-row held-out test split (`benchmarks/data/test.jsonl`, 0 duplicate overlap). See [DATA_PROVENANCE.md](benchmarks/DATA_PROVENANCE.md) for full audit.
* **PhraseBank QLoRA Fine-Tuning:** Executed locally on Apple Silicon Metal via `mlx_lm lora` on 4-bit `mlx-community/Llama-3.2-1B-Instruct-4bit` (`--mask-prompt`, 8 layers, rank 8, 1 full epoch / 436 steps, validation loss `0.786 -> 0.123`).
* **Optimization & Loss Convergence (Supporting Material):** Cross-entropy training loss converged in both the initial T4 run (`4.69 -> 1.01`) and the PhraseBank MLX QLoRA run (`val 0.786 -> 0.123`), though empirical evaluation demonstrates that Macro-F1 and Accuracy—not training loss—capture real generalization.
* **Telemetry & Tracking:** Initial T4 experiment telemetry tracked via [Weights & Biases](https://wandb.ai/ankith8804-sforger/huggingface).

---



## Roadmap

- [x] Phase 1: LoRA fine-tuning, 4-bit quantization, and local Apple Metal MPS runtime.
- [x] Phase 2: AST calculator sandboxing, dynamic ticker ingestion, and glassmorphic UI.
- [x] Phase 3: Hybrid ReAct orchestrator integration and Rich telemetry stream.

### Planned for v2.0
- [ ] Phase 4: ChromaDB vector store integration for semantic search over SEC 10-K/10-Q filings.
- [ ] Phase 5: Parallelized asynchronous batch processing for multi-ticker comparative intelligence.
---

## License

Distributed under the MIT License. See `LICENSE` for more information.