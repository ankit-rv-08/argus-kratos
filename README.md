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
> Demonstrated that few-shot in-context learning (41% acc) outperforms QLoRA fine-tuning (29% acc) on out-of-domain financial text, while an end-to-end AST tool-calling pipeline achieves 54.3% accuracy (0.00 median absolute error) vs. 5.7% accuracy (2.00 median absolute error) for LLM-only math.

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
* **Domain Adaptation & Failure Analysis:** The QLoRA fine-tune suffered catastrophic forgetting. It not only defaulted to a 'Bullish' majority class (scoring 29.00%, worse than a naive 59.38% majority baseline), but it also failed at the risk-factor extraction task, merely copying 3-word snippets from the input text rather than generating synthesized risk factors. The few-shot base model (41% accuracy) outperformed both the fine-tune and the zero-shot base model. We recommend few-shot prompting over fine-tuning for small models on out-of-domain financial text.
* **4-bit Quantization:** Merged adapters and quantized into a compact **Q4_K_M GGUF** binary (~800 MB footprint).
* **Apple Silicon Metal Acceleration:** Executes locally via `llama-cpp-python` with Apple Metal Performance Shaders (`GGML_METAL=on`). Operates at **~24-45 tokens/sec** with zero external API calls, zero data egress, and zero cloud token overhead.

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

All models were evaluated on the **Financial PhraseBank** benchmark (stratified held-out test partition, zero training contamination) and the **Argus Capital-Structure Arithmetic Benchmark** directly on Apple Silicon unified memory using Metal Performance Shaders (`GGML_METAL=on`). Every metric is empirically measured and reproducible via `benchmarks/evaluate.py` and `benchmarks/evaluate_ast.py`.

### 1. Financial Sentiment Benchmark (Financial PhraseBank)

| Model / Configuration | Precision | Accuracy | Macro-F1 | F1 (Bearish) | F1 (Neutral) | F1 (Bullish) | p50 Latency (Metal MPS) | p95 Latency (Metal MPS) | Throughput | Cost / 1k Queries |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Naive Majority Class Baseline** | — | 59.38% | 0.2483 | 0.0000 | 0.7451 | 0.0000 | — | — | — | $0.00 |
| **Base Llama-3.2-1B** (Zero-Shot) | 4-bit `Q4_K_M` | 29.00% | 0.1499 | 0.0000 | 0.0000 | 0.4496 | 1.369 s | 2.535 s | 21.2 tok/s | **$0.00** |
| **Base Llama-3.2-1B** (Few-Shot, 3 Exemplars) | 4-bit `Q4_K_M` | **41.00%** | **0.4598** | **0.8727** | 0.0000 | **0.5066** | **0.687 s** | **1.251 s** | 23.3 tok/s | **$0.00** |
| **Kratos QLoRA Fine-Tune** (Zero-Shot) | 4-bit `Q4_K_M` | 29.00% | 0.1499 | 0.0000 | 0.0000 | 0.4496 | 0.953 s | 1.690 s | **24.0 tok/s** | **$0.00** |
| **Hosted Cloud Model** (e.g. GPT-4o-mini / Gemini Flash) | Cloud API | *[TODO: Pending API Key]* | *[TODO]* | *[TODO]* | *[TODO]* | *[TODO]* | *[TODO]* | *[TODO]* | *[TODO]* | *[TODO: Pending API Key]* |

> **Evaluation Findings & Majority Baseline Analysis:**
> * **The Fine-Tune Failure Story:** The QLoRA fine-tune suffered catastrophic forgetting. It not only defaulted to a 'Bullish' majority class (scoring 29.00%, worse than a naive 59.38% majority baseline), but it also failed at the risk-factor extraction task, merely copying 3-word snippets from the input text rather than generating synthesized risk factors.
> * **Majority Baseline Comparison:** The held-out test split is 59.38% Neutral (576/970), 28.14% Bullish (273/970), and 12.47% Bearish (121/970). The base model zero-shot accuracy of 29.00% is 30.38 percentage points worse than the naive majority-class baseline (59.38% Neutral). Both zero-shot models suffered class collapse onto the first option in the prompt token distribution.
> * **In-Context Learning Advantage:** In contrast, the base model with 3-shot in-context learning achieved the strongest performance (41.00% accuracy, 0.8727 F1 on Bearish). The few-shot base model (41% accuracy) outperformed both the fine-tune and the zero-shot base model. We recommend few-shot prompting over fine-tuning for small models on out-of-domain financial text.
> * **Local MPS Latency:** All measured latencies (1.369s p50 for base zero-shot vs 0.953s p50 for fine-tune, and 0.687s p50 for few-shot) represent local Apple Silicon Metal Performance Shaders (MPS) unified memory execution, completely offline with zero network transit or cloud API latency.
> * **Hosted Model Evaluation:** Note: Hosted model evaluation is marked TODO as it requires paid API access. We do not estimate metrics.

---

### 2. Raw Generation Comparison: Base vs. Fine-Tune

Inspecting the raw outputs reveals that the fine-tuned model did not learn generalized risk synthesis; it defaulted to a "Bullish" classification while merely copying short 3-word verbatim fragments from the context:

| # | Ground Truth | Context Excerpt | Base Llama-3.2-1B Raw Generation | Kratos QLoRA Fine-Tune Raw Generation | Fine-Tune Error Pattern |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | Neutral | *"Following the payment made in April, the company has EUR 23.0M in loans..."* | `{"sentiment": "Bullish", "risk_factor": "Increasing debt obligations"}}` | `{"sentiment": "Bullish", "risk_factor": "Payment made in April"}}` | Copied 4-word snippet verbatim |
| **2** | Neutral | *"The share subscription period for C options will commence on 1 Sept..."* | `{"sentiment": "Bullish", "risk_factor": "The expiration date is in future, bullish indicator."}` | `{"sentiment": "Bullish", "risk_factor": "Shorter expiration period"}}` | Hallucinated "shorter" qualifier |
| **3** | Neutral | *"Aspocomp intends to set up a plant to manufacture printed circuit boards..."* | `{"sentiment": "Bullish", "risk_factor": "Investment in new manufacturing plant with high capex."}` | `{"sentiment": "Bullish", "risk_factor": "Investment in new manufacturing facility"}}` | Paraphrased 4-word span |
| **4** | Bullish | *"Finnish Rautaruukki has been awarded a contract to supply and install..."* | `{"sentiment": "Bullish", "risk_factor": "The contract award is a positive development..."}` | `{"sentiment": "Bullish", "risk_factor": "Contract award"}}` | Copied 2-word fragment verbatim |
| **5** | Bearish | *"Finnish Bank of Åland reports operating profit fell to EUR 4.9 mn..."* | `{"sentiment": "Bullish", "risk_factor": "Falling operating profit due to increased competition."}` | `{"sentiment": "Bullish", "risk_factor": "Bank's financial performance"}` | Extracted generic 3-word title; missed negative delta |

---

### 3. Confusion Matrices

#### Base Llama-3.2-1B (Zero-Shot)
```text
                  Predicted Bearish   Predicted Neutral   Predicted Bullish
Actual Bearish            0                   0                  26
Actual Neutral            0                   0                 116
Actual Bullish            0                   0                  58
```
*Zero-shot base collapse: the uncalibrated zero-shot instruct prompt assigns all mass to Bullish without contextual risk sensitivity.*

#### Base Llama-3.2-1B (Few-Shot, 3 Exemplars)
```text
                  Predicted Bearish   Predicted Neutral   Predicted Bullish
Actual Bearish           24                   0                   2
Actual Neutral            5                   0                 111
Actual Bullish            0                   0                  58
```
*Few-shot prompting unlocks high-precision downside risk detection: Bearish Recall reaches **92.31%** (24/26) and Precision reaches **82.76%** (F1 = 0.8727).*

#### Kratos QLoRA Fine-Tune (Zero-Shot)
```text
                  Predicted Bearish   Predicted Neutral   Predicted Bullish
Actual Bearish            0                   0                  26
Actual Neutral            0                   0                 116
Actual Bullish            0                   0                  58
```

---

### 4. Qualitative Failure Case Analysis

| Case ID & Financial Headline | Ground Truth | Predicted | Primary Root Cause |
| :--- | :--- | :--- | :--- |
| **#1: Comparative Downtrends**<br/>*"Operating profit, excluding non-recurring items, totalled EUR 1.0 mn, down from EUR 1.6 mn."* | **Bearish** | **Bullish** *(Zero-Shot)*<br/>**Bearish** *(Few-Shot)* | Zero-shot attention anchors heavily on positive nominal tokens (*"profit"*, *"EUR 1.0 mn"*), neglecting comparative decrement phrases (*"down from"*). Few-shot exemplars successfully steer attention to the relational drop. |
| **#2: Nominal Price vs. Percent Decline**<br/>*"Nokia's U.S. shares were 3.3 percent lower at $ 12.73 by 1750 GMT."* | **Bearish** | **Bullish** *(All Models)* | Co-occurrence of standard trading identifiers and absolute dollar figures triggers equity-activity bias, blinding the model to the explicit negative percent change. |
| **#3: Operational Restructuring Over-Penalization**<br/>*"As a result, a total of 82 employees would be given notice."* | **Neutral** | **Bearish** *(Few-Shot)* | In corporate reporting, factual labor notifications without reported adverse financial losses are annotated as Neutral. Few-shot conditioning over-weights workforce reduction terms (*"given notice"*), falsely classifying it as an operational crisis. |
| **#4: Mixed Multi-Clause Financial Signals**<br/>*"In the first half of 2008, operating profit fell to EUR 11.8 mn from EUR 18.9 mn, while net interest income increased to EUR 20.9 mn."* | **Bearish** | **Bullish** *(Zero-Shot)*<br/>**Bearish** *(Few-Shot)* | Competing clauses (operating profit contraction vs. interest income growth) create conflicting token activations; ungrounded zero-shot defaults to positive expansion, whereas few-shot priors correctly prioritize core operating profit contraction. |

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
Run the empirical benchmark evaluation on the Financial PhraseBank dataset:
```bash
# Prepare dataset split
python benchmarks/prepare_data.py

# Evaluate Base, Few-Shot, and Fine-Tuned models
python benchmarks/evaluate.py --limit 200 --models base_zero_shot base_few_shot fine_tuned

# Evaluate AST Sandbox vs. LLM-Only Arithmetic (35 ratio cases)
python benchmarks/evaluate_ast.py
```

---

## Training Provenance & MLOps

* **Dataset Lineage:** Fine-tuning corpus (`zeroshot/twitter-financial-news-sentiment`, Parquet-backed) verified with zero data leakage against the held-out evaluation benchmark (`takala/financial_phrasebank`). See [DATA_PROVENANCE.md](benchmarks/DATA_PROVENANCE.md) for full audit.
* **Supervised Fine-Tuning:** Executed via Unsloth on an NVIDIA Tesla T4 using 4-bit QLoRA optimizations.
* **Optimization & Loss Convergence (Supporting Material):** Cross-entropy training loss reduced from **4.69** to **1.01** across 3 epochs. While reported in ML tracking logs, actual operational efficacy is validated through the Macro-F1 and AST precision benchmarks detailed above.
* **Telemetry & Tracking:** Experiment telemetry, learning rate schedules, and gradient updates tracked live via [Weights & Biases](https://wandb.ai/ankith8804-sforger/huggingface).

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