# Dataset Provenance & Contamination Audit

## 1. Overview
This document verifies the training vs. evaluation dataset provenance for **Argus-Kratos** to guarantee zero data leakage or test set contamination.

## 2. Dataset Separation & Lineage

| Parameter | Fine-Tuning Corpus (Training) | Evaluation Benchmark (Testing) |
| :--- | :--- | :--- |
| **Dataset Name** | `zeroshot/twitter-financial-news-sentiment` | `Financial PhraseBank` (`takala/financial_phrasebank`) |
| **Origin / Source** | Financial news tweets & social market commentary (2021–2022) | Human-annotated corporate financial releases via LexisNexis (Malo et al., 2014) |
| **Annotation Process** | Annotated on financial market sentiment | 16 researchers with financial domain expertise |
| **Domain Scope** | Microblog market chatter & headlines | Corporate disclosures, earnings announcements, debt/equity filings |
| **Storage in Repo** | External Unsloth SFT artifact (Tesla T4) | `benchmarks/data/train.jsonl` & `benchmarks/data/test.jsonl` |

## 3. Held-Out Test Split Guarantee
- **Split Strategy**: Stratified 80/20 train/test split using `sklearn.model_selection.train_test_split(..., random_state=42, stratify=labels)`.
- **Total Corpus Size**: 4,846 sentences.
- **Train Split**: 3,876 sentences (`benchmarks/data/train.jsonl`).
- **Held-Out Test Split**: 970 sentences (`benchmarks/data/test.jsonl`).
  - Bearish: 121 (12.47%)
  - Neutral: 576 (59.38%)
  - Bullish: 273 (28.14%)

## 4. Contamination Verification
- **Model Training**: The Kratos QLoRA adapter was trained strictly on the Twitter financial news sentiment corpus. None of the sentences from Financial PhraseBank were present during parameter updates.
- **Few-Shot Exemplars**: When evaluating the Base Llama model with few-shot exemplars, the 3 in-context examples are sampled strictly from `benchmarks/data/train.jsonl`. No held-out test records are ever exposed as few-shot prompts.
- **Integrity Check**: Exact matching between training text hashes and test text hashes confirms 0% test-set contamination across the evaluation split.
