# Tractus: Open-Weight Multimodal Decision Foundation Models

[![arXiv](https://img.shields.io/badge/arXiv-2611.40633-b31b1b.svg)](https://arxiv.org/abs/2611.40633)
[![License: Modified MIT](https://img.shields.io/badge/License-Modified%20MIT-blue.svg)](./LICENSE)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Tractus%20Models-ffd21e.svg)](https://huggingface.co/Ethan33X)
[![Context Window](https://img.shields.io/badge/Context-256K%20Tokens-purple)](https://arxiv.org/abs/2611.40633)
[![Backbone](https://img.shields.io/badge/Backbone-Qwen3.5%20Multimodal-orange)](https://github.com/XieShaocong33Ethan/Tractus)
[![Single-Pass System 1](https://img.shields.io/badge/System%201-Single--Pass%20Readout-green)](https://github.com/XieShaocong33Ethan/Tractus)

**Tractus** is an open-weight family of **Multimodal Decision Foundation Models** (`0.8B`, `2B`, `4B`, `9B`) post-trained from [`Qwen/Qwen3.5-Base`](https://huggingface.co/Qwen). Given an input state (text, structured JSON/tables, or multimodal context) and a set of candidate options, Tractus returns a calibrated probability distribution over every option in a **single forward pass** with **0 generated tokens**.

## Tractus vs. Frontier Commercial APIs & Qwen3.5 (At a Glance)

**Paper**: [Tractus: Fast Dual-Mode Decision Foundation Models with Temperature-Guided Deliberation (`arXiv:2611.40633`)](https://arxiv.org/abs/2611.40633)

### Flagship (`9B`) vs. Commercial APIs & Official Qwen3.5 Baselines (831-Task Suite + Matched-GPU Latency)

Evaluated on the **831-item Exploratory Commercial Suite** (`JevBench-231` + `6 x 100` shared tasks) at `262,144`-token context (`BF16`, single-order prefill, raw Thermostasis ECE with zero validation-fitted temperature scalars; System 2 `max_new_tokens=8192`). **`Tractus-9B (GO)`** uses **Gap-Only routing** (escalating iff $\Delta z \le e$). Official **Qwen3.5** baselines run on the exact same 831 items (single official prompt, matched single-GPU BF16), whereas Tractus selects the best of 3 prompt templates per task; external commercial API columns cite [DataCamp's published full-split reference scores](https://www.datacamp.com/blog/gemini-decision-1):

| Benchmark (`Split / Metric`) | `Tractus-decision-9B` | `Tractus-9B` (`Dual`) | `Tractus-9B` (`GO`) | Qwen3.5-9B (`Think`) | Qwen3.5-4B (`Think`) | Gemini Decision 1 | TypeSafe Jev 1.14 | GPT-6 Luna (Decisions API) | Gemini 3.5 Flash-Lite (minimal) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **JevBench** (`Public / 231`) | 80.52% | 88.74% | **92.21%** | **93.07%** | 89.18% | 92.2% | 90.0% | 90.9% | 86.6% |
| **Amazon ESCI** (`Macro-F1, n=100`) | 63.12% | 59.23% | 55.75% | **65.23%** | 62.69% | 58.7% | 56.7% | 54.7% | 47.2% |
| **New Yorker Caption** (`n=100`) | 78.00% | 65.00% | 64.00% | 68.00% | 66.00% | **79.7%** | 72.0% | 68.4% | 73.7% |
| **Mind2Web Multimodal** (`n=100`) | **88.00%** | 85.00% | 85.00% | 79.00% | 78.00% | 86.2% | 86.8% | 81.8% | 78.0% |
| **PubMedQA** (`n=100`) | 76.00% | 70.00% | 65.00% | 74.00% | 70.00% | **79.8%** | 78.2% | 74.4% | 77.6% |
| **Global-MMLU-Lite** (`12 Non-EN, n=100`) | 67.00% | 77.00% | 79.00% | 72.00% | 71.00% | **86.0%** | 85.0% | 79.6% | 78.8% |
| **When2Call** (`n=100`) | 75.00% | **84.00%** | **84.00%** | **84.00%** | 81.00% | 79.9% | 82.0% | 70.4% | 60.9% |
| **Pooled Top-1 ECE** (`7 shared evals`, ↓) | **0.0245** | 0.0528 | 0.0280 | — | — | 0.0250 | 0.0494 | 0.0721 | 0.2104 |
| **Parse Fail / S2 Esc. or Mean Tok** | **0 / 0** | **0 / 352\*** | **0 / 480\*** | 44 / 2,925 | 65 / 2,925 | — | — | — | — |
| **Seq. Med. Lat (`batch=1`, Matched GPU, ↓)** | **47.4 ms** *(0.14 s 3-tpl)* | **0.69 s** | 7.22 s | 26.00 s | 14.36 s | — | — | — | — |

*\*`Tractus-decision-9B` resolves all 831 items in `0` generated tokens (`47.4 ms` 1-prompt / `0.14 s` 3-prompt median, `0` parse failures); `Tractus-9B (Dual)` resolves `479/831` items without decoding (`352` escalated, `4` Ratchet rescues, `0.69 s` median, `0` parse failures) vs. `26.00 s` (`2,925` mean tokens, `44` parse failures) for `Qwen3.5-9B (Think)`; `Tractus-9B (GO)` reaches `92.21%` JevBench at `7.22 s` median (`480` escalated, `4` Ratchet rescues, `0` parse failures). Pooled Top-1 ECE uses DataCamp's 10-bin convention with raw unfitted Thermostasis (optional 5-fold OOF temperature scaling: `9B Dual 0.0836`, `9B GO 0.0269`, `9B dec. 0.0395`, `4B Dual 0.0107`, `4B dec. 0.0145`, `2B dec. 0.0197`).*

### Unified-Prompt Full-Split Comparison (`9B` & `4B`) vs. Commercial APIs (7 Shared Core Benchmarks, `N=7,235`)

Single unified `chat_template` prompt (no multi-prompt selection, zero OOF calibration fitting) across all 7 full-split shared benchmarks vs. published [DataCamp commercial API full-split scores](https://www.datacamp.com/blog/gemini-decision-1):

| Benchmark (`Split / Metric`) | `Tractus-9B` (`Dual`) | `Tractus-decision-9B` | `Tractus-4B` (`Dual`) | `Tractus-decision-4B` | Gemini Decision 1 | TypeSafe Jev 1.14 | GPT-6 Luna (Decisions API) | Gemini 3.5 Flash-Lite (minimal) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **JevBench** (`Public / 231`) | 90.91% | 79.22% | 88.31% | 76.19% | **92.2%** | 90.0% | 90.9% | 86.6% |
| **Amazon ESCI** (`Macro-F1, n=2,000`) | 46.26% | 37.68% | 46.39% | 41.07% | **58.7%** | 56.7% | 54.7% | 47.2% |
| **New Yorker Caption** (`Text-only, n=528`) | 67.05% | 65.72% | 52.65% | 49.43% | **79.7%** | 72.0% | 68.4% | 73.7% |
| **Mind2Web Multimodal** (`n=276`) | **87.32%** | 86.23% | 84.78% | 86.96% | 86.2% | 86.8% | 81.8% | 78.0% |
| **PubMedQA** (`n=1,000`) | 73.30% | 75.60% | 69.00% | 69.20% | **79.8%** | 78.2% | 74.4% | 77.6% |
| **Global-MMLU-Lite** (`12 Non-EN, n=1,200`\*) | 81.67% | 73.50% | 77.33% | 67.08% | **86.0%** | 85.0% | 79.6% | 78.8% |
| **When2Call** (`n=2,000`) | **82.20%** | 76.05% | 80.30% | 65.20% | 79.9% | 82.0% | 70.4% | 60.9% |
| **Top-1 ECE** (`7 shared evals`, ↓) | 0.2228 | 0.0889 | 0.2609 | 0.1068 | **0.0250** | 0.0494 | 0.0721 | 0.2104 |

*\*Full-split ECE above uses 15-bin sample-weighted raw Thermostasis over `N=7,235` items (`JevBench-231` dual-mode ECE is `0.0678` at `9B` and `0.0767` at `4B`); unit-temperature softcapping (`T=1`) achieves lower OOD 15-bin wECE (`0.0616` at `9B`, `0.0663` at `4B`; see [arXiv:2611.40633](https://arxiv.org/abs/2611.40633) Table 3b).*

---

## Highlights

- **Zero-Decode-Latency Single-Pass Decisions (`0` Generated Tokens)**: Avoids multi-token decoding latency by scoring `2–255` candidate keys in a single prefill pass with `0` generated tokens and a **99.9% smaller readout projection** (skipping the `248,320`-way vocabulary head) via **Thermostasis** (optional Binary Prior Shift $\rightarrow$ $\tanh$ logit softcapping `C = 30.0` $\rightarrow$ zero-sum centering $\rightarrow$ analytic 2D $e$-Thermostat with zero validation-fitted temperature scalars; the two optional static binary priors `+3.2` hallucination on RAGTruth and `-0.75` phishing on PhishNChips trigger only in Decision Index 0.3, with `z_0 = 0` across all 9 primary benchmarks and OOD `19,887`), avoiding decoding bottlenecks and output-parsing failures.
- **Multimodal `Qwen3.5` Hybrid Architecture (`256K` Context, `4×` KV Cut)**: Built on the `Qwen3.5` `3:1` hybrid Gated DeltaNet + Gated Attention vision-language backbone (`262,144`-token context), cutting BF16 KV-cache memory **4×** at `256K` (`34.36 GB -> 8.59 GB`) while reusing **100%** of the live prefill KV state with zero re-prefill upon System 2 escalation.
- **Two Complementary Model Lines**:
  - **Single-Pass Decision Models (`Ethan33X/Tractus-decision-{0.8B,2B,4B,9B}`)**: Pure System 1 single-pass decision engines (`tags: decision-model`, `quickstart.py`) evaluated on the **Decision Index 0.3** suite.
  - **Dual-Mode & Gap-Only (`GO`) Decision Models (`Ethan33X/Tractus-{0.8B,2B,4B,9B}`)**: Pair System 1 single-pass scoring with adaptive System 2 deliberation (`quickstart_dual_mode.py --mode tractus` for Joint routing, or `--mode go` for Gap-Only routing) for complex policy conflicts.
- **4 End-to-End Real-World Demos**: Ships with 4 interactive applications (Autonomous Web Navigation, Full-Duplex Meeting Sentinel, Multi-Intent Banking & Service Router, and `JevBall` 22-Agent Spatial Dynamics under a `300 ms` SLA) running live on Apple Silicon Metal GPU (MLX INT4) and CUDA/PyTorch (BF16).

---

## 1. Model Family & Verified Public Benchmarks

| Scale | Single-Pass Model (`System 1`) | Dual-Mode Model (`System 1 + System 2`) | Total / Backbone Params | Layers (`DeltaNet + Attn`) | Hidden / FFN Dim | Context Window |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **0.8B** | [`Ethan33X/Tractus-decision-0.8B`](https://huggingface.co/Ethan33X/Tractus-decision-0.8B) | [`Ethan33X/Tractus-0.8B`](https://huggingface.co/Ethan33X/Tractus-0.8B) | 0.82B / 0.58B | 24 (`18 + 6`) | 1,024 / 3,584 | 262,144 |
| **2B** | [`Ethan33X/Tractus-decision-2B`](https://huggingface.co/Ethan33X/Tractus-decision-2B) | [`Ethan33X/Tractus-2B`](https://huggingface.co/Ethan33X/Tractus-2B) | 1.88B / 1.48B | 24 (`18 + 6`) | 2,048 / 6,144 | 262,144 |
| **4B** | [`Ethan33X/Tractus-decision-4B`](https://huggingface.co/Ethan33X/Tractus-decision-4B) | [`Ethan33X/Tractus-4B`](https://huggingface.co/Ethan33X/Tractus-4B) | 4.21B / 3.57B | 32 (`24 + 8`) | 2,560 / 9,216 | 262,144 |
| **9B** | [`Ethan33X/Tractus-decision-9B`](https://huggingface.co/Ethan33X/Tractus-decision-9B) | [`Ethan33X/Tractus-9B`](https://huggingface.co/Ethan33X/Tractus-9B) | 9.24B / 8.12B | 32 (`24 + 8`) | 4,096 / 12,288 | 262,144 |

### 1.1 Decision Index 0.3 (2,172-Item Probe) & JevBench 231 Summary (Unified `chat_template`)

| Scale Tier | Single-Pass (`Tractus-decision`) | Dual-Mode (`Tractus`) | Decision Index 0.3 Skill (Raw / Breadth) | `Tractus-decision` JevBench (231) | `Tractus` JevBench (231, E/S/H) | Recommended Mode | Single-Pass Exits (`Rec.`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **9B** (`9.24B`) | `Tractus-decision-9B` | `Tractus-9B` | **46.03** (59.32% / 44.71) | 79.22% (183/231) | **90.91% (210/231)** *(48/72/90)* | **Dual-Mode (`Tractus`, 8K)** | **71.0%** (`Dual`) |
| **4B** (`4.21B`) | `Tractus-decision-4B` | `Tractus-4B` | **41.31** (55.56% / 40.00) | 76.19% (176/231) | **88.31% (204/231)** *(48/69/87)* | **Dual-Mode (`Tractus`, 8K)** | **43.7%** (`Dual`) |
| **2B** (`1.88B`) | `Tractus-decision-2B` | `Tractus-2B` | **29.27** (46.83% / 26.73) | **69.26% (160/231)** *(48/66/46)* | 65.37% (151/231) *(48/58/45)* | **Single-Pass (`Tractus-decision`)** | **100%** (`Single-Pass`) |
| **0.8B** (`0.82B`) | `Tractus-decision-0.8B` | `Tractus-0.8B` | **18.07** (37.66% / 17.10) | **72.73% (168/231)** *(48/66/54)* | 70.13% (162/231) *(HF 4K)* | **Single-Pass (`Tractus-decision`)** | **100%** (`Single-Pass`) |

*Notes*: Unified BF16 256K `chat_template` evaluation with zero out-of-fold fitting (`max_new_tokens=8192` on `2B/4B/9B` JevBench, Hugging Face `4096` at `0.8B`; the 1-item difference on 2B single-pass `160/231` vs `161/231` across separate runs reflects a BF16 left-padding/batching boundary shift rather than generation cap). Below `4B`, greedy System 2 rollouts suffer repetition collapse (`Tractus-decision` single-pass recommended). On edge Web Navigation (Apple Silicon MLX INT4), all four scales achieve **0% Premature DONE** and `100%` step accuracy.

### 1.1b Unified 9-Benchmark `chat_template` Scaling Panorama (`N=9,835` Items per Scale)

| Benchmark / Summary (`n`) | `0.8B decision` | `0.8B Tractus` | `2B decision` | `2B Tractus` | `4B decision` | `4B Tractus` | `9B decision` | `9B Tractus` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **JevBench-231\*** (`231`, Top-1) | **72.73%** | 70.13% | **69.26%** | 65.37% | 76.19% | **88.31%** | 79.22% | **90.91%** |
| Global-MMLU-EN (`400`) | **49.00%** | 47.50% | **60.00%** | 59.00% | 79.25% | **82.75%** | 82.25% | **85.75%** |
| Global-MMLU-Lite (`1,200`) | **39.92%** | 38.92% | 48.42% | **49.00%** | 67.08% | **77.33%** | 73.50% | **81.67%** |
| Global-MMLU-NonEN (`2,200`) | 38.23% | **39.14%** | **43.77%** | 43.59% | 60.14% | **72.55%** | 66.86% | **79.00%** |
| When2Call (`2,000`) | **39.85%** | 38.85% | **58.75%** | 57.05% | 65.20% | **80.30%** | 76.05% | **82.20%** |
| Amazon ESCI (`2,000`, Macro-F1) | 26.66% | **27.19%** | **29.54%** | 28.02% | 41.07% | **46.39%** | 37.68% | **46.26%** |
| Amazon ESCI† (`2,000`, Top-1) | **52.00%** | 48.25% | **55.75%** | 52.05% | **61.60%** | 61.10% | 60.50% | **62.45%** |
| Mind2Web (`276`) | **63.77%** | **63.77%** | 74.28% | **75.36%** | **86.96%** | 84.78% | 86.23% | **87.32%** |
| PubMedQA (`1,000`) | 67.50% | **67.80%** | **72.20%** | 67.60% | **69.20%** | 69.00% | **75.60%** | 73.30% |
| New Yorker Caption (`528`) | **32.95%** | 31.82% | **45.27%** | 43.75% | 49.43% | **52.65%** | 65.72% | **67.05%** |
| **9-Task Macro Mean** | **47.84%** | 47.23% | **55.72%** | 54.30% | 66.06% | **72.67%** | 71.46% | **77.05%** |
| **Pooled 9-Task Acc.** (`N=9,835` Top-1) | **46.22%** | 45.19% | **54.91%** | 53.19% | 64.57% | **72.08%** | 70.53% | **76.18%** |

*\*JevBench-231 uses `max_new_tokens=8192` at `2B/4B/9B` (`4096` HF at `0.8B`); the remaining 8 tasks use `4096`. †9-Task Macro Mean uses ESCI Macro-F1; Pooled 9-Task Acc. uses ESCI Top-1. On evidence-grounded queries such as PubMedQA, single-pass `Tractus-decision` avoids System 2 overthinking.*

### 1.1c Additional Edge-Tier, Multi-Scale & Multilingual Splits

### Edge Tiers (`2B` & `0.8B`) vs. Commercial APIs (Unified-Prompt Full Splits, `N=7,235`)

| Benchmark (`Split / Metric`) | `Tractus-2B` (`Dual`) | `Tractus-decision-2B` | `Tractus-0.8B` (`Dual`) | `Tractus-decision-0.8B` | Gemini Decision 1 | TypeSafe Jev 1.14 | GPT-6 Luna (Decisions API) | Gemini 3.5 Flash-Lite (minimal) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **JevBench** (`Public / 231`) | 65.37% | 69.26% | 70.13% | 72.73% | **92.2%** | 90.0% | 90.9% | 86.6% |
| **Amazon ESCI** (`Macro-F1, n=2,000`) | 28.02% | 29.54% | 27.19% | 26.66% | **58.7%** | 56.7% | 54.7% | 47.2% |
| **New Yorker Caption** (`Text-only, n=528`) | 43.75% | 45.27% | 31.82% | 32.95% | **79.7%** | 72.0% | 68.4% | 73.7% |
| **Mind2Web Multimodal** (`n=276`) | 75.36% | 74.28% | 63.77% | 63.77% | 86.2% | **86.8%** | 81.8% | 78.0% |
| **PubMedQA** (`n=1,000`) | 67.60% | 72.20% | 67.80% | 67.50% | **79.8%** | 78.2% | 74.4% | 77.6% |
| **Global-MMLU-Lite** (`12 Non-EN, n=1,200`) | 49.00% | 48.42% | 38.92% | 39.92% | **86.0%** | 85.0% | 79.6% | 78.8% |
| **When2Call** (`n=2,000`) | 57.05% | 58.75% | 38.85% | 39.85% | 79.9% | **82.0%** | 70.4% | 60.9% |
| **Top-1 ECE** (`7 shared evals`, ↓) | 0.0747 | 0.0674 | 0.3080 | 0.2839 | **0.0250** | 0.0494 | 0.0721 | 0.2104 |

#### Multi-Scale Tractus Scaling (`0.8B`–`9B`, Single-Order, 831-Task Exploratory Suite)

| Benchmark (`Split / Metric`) | `0.8B decision` | `0.8B Dual` | `2B decision` | `2B Dual` | `4B decision` | `4B Dual` | `9B decision` | `9B Dual` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **JevBench** (`Public / 231`) | **73.59%** | 72.29% | **71.43%** | 68.83% | 77.49% | **89.61%** | 80.52% | **88.74%** |
| **Amazon ESCI** (`Macro-F1, n=100`) | **32.96%** | 28.96% | **51.57%** | 48.06% | **67.10%** | 51.95% | **63.12%** | 59.23% |
| **New Yorker Caption** (`n=100`) | 36.00% | **39.00%** | **60.00%** | 57.00% | **66.00%** | 62.00% | **78.00%** | 65.00% |
| **Mind2Web Multimodal** (`n=100`) | **65.00%** | 64.00% | **74.00%** | **74.00%** | **84.00%** | 83.00% | **88.00%** | 85.00% |
| **PubMedQA** (`n=100`) | 65.00% | **67.00%** | **68.00%** | 66.00% | **70.00%** | 62.00% | **76.00%** | 70.00% |
| **Global-MMLU-Lite** (`12 Non-EN, n=100`) | **50.00%** | **50.00%** | **49.00%** | **49.00%** | 60.00% | **71.00%** | 67.00% | **77.00%** |
| **When2Call** (`n=100`) | **49.00%** | **49.00%** | **61.00%** | **61.00%** | 70.00% | **80.00%** | 75.00% | **84.00%** |
| **Pooled Top-1 ECE** (`7 shared evals`, ↓) | **0.0239** | 0.0385 | **0.0274** | 0.0389 | **0.0246** | 0.0499 | **0.0245** | 0.0528 |
| **S2 Escalated** (`Ratchet Rescued`) | 0 (`0`) | 327 (`131`) | 0 (`0`) | 559 (`224`) | 0 (`0`) | 614 (`7`) | 0 (`0`) | 352 (`4`) |

#### Global-MMLU-Lite Multilingual & Almanac Reference (Split-Separated)

Whereas DataCamp evaluates only the **12 Non-English** slice (`Gemini Decision 1`: `86.0%`, `TypeSafe Jev 1.14`: `85.0%`), public leaderboards such as **Benchmark Almanac** report **Global-MMLU-Lite Full (all 15 languages incl. English)**. Both Tractus's evaluated multilingual slices and the Almanac external models are reported cleanly in separate tables so splits are never conflated:

| Scale | `Tractus` (`Dual`, EN-400) | `Tractus-decision` (`EN-400`) | `Tractus` (`Dual`, 12 Non-EN) | `Tractus-decision` (`12 Non-EN`) | `Tractus` (`Dual`, 22 Non-EN) | `Tractus-decision` (`22 Non-EN`) | `Tractus-decision` (`23-lang Full, n=9,200`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **9B** | **85.75%** | 82.25% | **81.67%** | 73.50% | **79.00%** | 66.86% | 67.77% |
| **4B** | **82.75%** | 79.25% | **77.33%** | 67.08% | **72.55%** | 60.14% | 61.40% |
| **2B** | 59.00% | **60.00%** | **49.00%** | 48.42% | 43.59% | **43.77%** | 44.48% |
| **0.8B** | 47.50% | **49.00%** | 38.92% | **39.92%** | **39.14%** | 38.23% | 38.15% |

| External Reference (`Benchmark Almanac Full`, 15 langs incl. EN) | GPT-6 Sol | GPT-6 Astra | GPT-6 Luna | Gemma 4 31B IT | Gemini 3.5 Flash-Lite | Gemma 4 26B A4B | DeepSeek-V3.1 | Gemma 3 (`27B / 4B / 1B`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full Score (15 langs incl. EN)** | **94.1%** | 92.6% | 92.0% | 90.7% | 89.5% | 85.7% | 80.4% | 76.3% / 65.1% / 34.2% |

### 1.2 Decision Index 0.3 Area Breakdown (2,172-Item Stratified Probe: Skill / Raw Accuracy)

| Capability Area | Suite Weight | `Tractus-decision-0.8B` | `Tractus-decision-2B` | `Tractus-decision-4B` | `Tractus-decision-9B` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Tools & Automation** | 18.3% | **23.84** *(32.63%)* | **43.24** *(49.01%)* | **53.63** *(58.81%)* | **58.15** *(62.03%)* |
| **Language Understanding** | 25.8% | **27.65** *(48.99%)* | **41.16** *(59.31%)* | **53.19** *(67.67%)* | **60.40** *(73.21%)* |
| **Retrieval & Classification** | 20.0% | **15.26** *(33.30%)* | **31.79** *(49.65%)* | **37.97** *(53.24%)* | **37.44** *(54.77%)* |
| **Knowledge & Reasoning** | 25.8% | **10.45** *(33.72%)* | **11.52** *(33.10%)* | **26.06** *(44.01%)* | **31.71** *(47.33%)* |
| **Arts & Human Taste** | 10.0% | **8.10** *(36.48%)* | **13.79** *(40.48%)* | **34.19** *(52.87%)* | **40.95** *(58.53%)* |
| **Balanced Overall Index** | **100%** | **18.07** *(37.66%)* | **29.27** *(46.83%)* | **41.31** *(55.56%)* | **46.03** *(59.32%)* |

**Evaluation Scope**: Tractus Decision Index 0.3 scores are evaluated on a **2,172-item stratified probe** (`1,932` indexed + `240` unindexed requests across 43 active catalogs; `complete: false` in `scores.json`, matching [arXiv:2611.40633](https://arxiv.org/abs/2611.40633) Table 4a / Appendix Table A2). Public leaderboard baselines cite published full-suite reference scores; a full `140,178`-request official submission (`complete: true`) is pending.

Stratified `2,172`-item probe outputs (`scores.json`, `index.json`, `benchmark-summary.json`, `environment.json`, and `results.jsonl.gz`) are archived in [`Ethan33X/tractus-decision-index-0.3`](https://huggingface.co/datasets/Ethan33X/tractus-decision-index-0.3).

---

## 2. Four Interactive Production Demos & Unified Web Cockpit

This repository includes **4 standalone interactive demos** and a **Unified Web Cockpit** (`demos/run_web_ui.py`), all driven by real neural forward passes on Apple Silicon Metal GPU (MLX INT4) or PyTorch (CUDA/MPS) with zero mock data:

<p align="center">
  <img src="assets/demo1_web_agent.gif" alt="Demo 1: Autonomous Web Navigation Agent" width="100%" />
</p>

1. **Demo 1: Autonomous Web Navigation Agent (`/demo1` & `demos/run_demo1_web_agent.py`)**
   - **5 Live Scenarios + Causal Refusal**: The Web UI & Playwright suite (`/demo1`) navigates 4 local interactive web portals (**Google Flights** 10-flight matrix, **Casa Flora** property booking, **MegaStore** electronics checkout, **Global Service** 25+ country GDPR onboarding) plus **1 live public airline website (`https://hk.trip.com/flights/`)**, refusing impossible routes (`Atlantis` -> `BLOCKED` at `4B`/`9B` with `93.4%`/`77.7%` confidence; conservative `WAIT` below `4B`). Standalone CLI (`demos/run_demo1_web_agent.py`) runs the multi-step `MockWebApp` travel form.
   - **Multi-Scale MLX INT4 (`bits=4, group_size=64`) Edge Performance**: Achieves **100% (5/5) scenario completion**, **100% (20/20) step accuracy**, and **0% Premature DONE** across all four scales (`0.8B` `909 MB`, `2B` `1.0 GB`, `4B` `2.2 GB`, `9B` `6.1 GB` disk), executing every navigation step in **1 prefill pass with `0` generated tokens** (zero autoregressive decoding latency).

<p align="center">
  <img src="assets/demo2_meeting_sentinel.gif" alt="Demo 2: Full-Duplex Meeting Sentinel" width="100%" />
</p>

2. **Demo 2: Full-Duplex Meeting Sentinel (`/demo2` & `demos/run_demo2_meeting_sentinel.py`)**
   - **Real-Time Meeting Stream Arbitration**: 4-speaker hardware BOM budget review (**Edinburgh AMI Corpus `IS1008d`**, 12 streamed ASR transcript slices over `63.6 s`, `3/12` filler slices; Tractus operates on streamed ASR text transcripts rather than raw audio waveforms) synchronized with a live prototype BOM ledger (`€12.50` cap, OLED trade-off, `€50M` profit target). Classifies each utterance over **`[FILLER, QUESTION, COMMAND, STATEMENT]`** into `[SILENT_OBSERVE, DISPATCH_TASK, SUPPLEMENT_TASK]` in a **single prefill pass with `0` generated tokens** across all four scales (`2B`/`4B`/`9B` recommended for minimal fillers).

<p align="center">
  <img src="assets/demo3_service_router.gif" alt="Demo 3: Multi-Intent Banking & Service Router" width="100%" />
</p>

3. **Demo 3: Multi-Intent Banking & Service Router (`/demo3` & `demos/run_demo3_service_router.py`)**
   - **Multi-Head Complaint Triage**: Customer support workbench streaming ASR text transcripts from **PolyAI MINDS-14** complaint audio (`32.77 s`; audio playback is for demonstration while Tractus evaluates the streamed text transcripts) alongside a Customer 360 profile and 3-row ledger (`-$200.00` `Unauthorized POS Charge`, `FLAGGED HIGH-RISK`). Replaces `50–85 s` IVR dial trees with 4 binary risk passes (`Billing Dispute`, `Handoff Demand`, `Regulatory/Legal Threat`, `Emotional Distress`) plus banking-intent routing via single-pass prefill (`0` generated tokens per pass, avoiding autoregressive CoT delay and JSON parse failures).

<p align="center">
  <img src="assets/demo4_spatial_dynamics.gif" alt="Demo 4: Real-Time 22-Agent Spatial Dynamics" width="100%" />
</p>

4. **Demo 4: Real-Time 22-Agent Spatial Dynamics — JevBall (`/demo4` & `demos/run_demo4_spatial_dynamics.py`)**
   - **Sub-Deadline Multi-Agent Tactical Control**: 22-player `105m x 68m` football arena enforcing a **`300.0 ms`** per-tick carrier SLA deadline (vs `366.0 ms` cloud API baseline), scoring **up to 14 typed candidates** (`PASS`, `SHOT`, `DRIBBLE`) from tackle threat ETA, lane clearance, offside margin, and `xG` in a single prefill pass with **`0` generated tokens per tick**, achieving **`0%` deadline misses** on edge **`Tractus-0.8B` MLX INT4**.

### Running the Demos

```bash
# Install dependencies (add mlx-lm on Apple Silicon Metal GPU)
pip install torch transformers accelerate aiohttp

# Launch the Unified Web Cockpit (Web UI & Demos 1–3 support --engine mlx or pytorch; --model-size 0.8b/2b/4b/9b)
python demos/run_web_ui.py --engine mlx --model-size 0.8b --port 8080

# Or run standalone CLI demos:
python demos/run_demo1_web_agent.py --engine mlx --model-size 0.8b --max-steps 25
python demos/run_demo2_meeting_sentinel.py --engine mlx --model-size 0.8b
python demos/run_demo3_service_router.py --engine mlx --model-size 0.8b
# Demo 4 accepts --engine mlx (Metal GPU) or --engine unified (PyTorch CUDA/MPS/CPU)
python demos/run_demo4_spatial_dynamics.py --mode match --engine mlx --model-size 0.8b
```

---

## 3. Quickstart (`transformers` & All 3 Canonical Modes)

Tractus exposes three operating modes over the same checkpoint family:
1. **Pure System 1 (`Tractus-decision`)**: Single prefill pass, 0 generated tokens, calibrated probabilities (`quickstart.py`).
2. **Joint Dual-Mode (`Tractus`, default, >=4B recommended)**: Escalates to System 2 iff `delta_z <= e` **and** `p_max^{S1} < 0.80`, guarded by the Safety Ratchet (`quickstart_dual_mode.py --mode tractus`).
3. **Gap-Only (`GO`, higher accuracy on hard reasoning)**: Escalates to System 2 iff `delta_z <= e`, omitting the `p_max^{S1} < 0.80` confidence guard (`quickstart_dual_mode.py --mode go`).

```bash
# 1) Pure System 1 (`Tractus-decision`): single-pass calibrated scoring (0 generated tokens)
python quickstart.py --model Ethan33X/Tractus-decision-0.8B

# 2) Joint Dual-Mode (`Tractus`): System 1 + adaptive System 2 + Safety Ratchet (>=4B recommended)
python quickstart_dual_mode.py --model Ethan33X/Tractus-4B --mode tractus

# 3) Gap-Only (`GO`): escalates whenever delta_z <= e (higher accuracy on multi-rule reasoning)
python quickstart_dual_mode.py --model Ethan33X/Tractus-9B --mode go
```

### Unified Python API (One Checkpoint, 3 Modes)

```python
from apse.inference.unified_decision_engine import UnifiedDecisionEngine

engine = UnifiedDecisionEngine(
    model_size="4b",
    quant_mode="bf16",      # or "int4" for block-wise INT4 quantization
    device="cuda",          # or "cpu"
    checkpoint_path="Ethan33X/Tractus-4B",
)
options = {
    "A": "Approve under emergency airport-closure exception",
    "B": "Deny because nightly rate exceeds $250",
    "C": "Escalate for missing VP Finance signature only",
}
prompt = (
    "State: Policy denies >$250/night unless approved by VP Finance or accompanied by an emergency "
    "airport-closure notice. Receipt: $310/night; storm closure confirmed; VP Finance out of office.\n"
    "Question: Should the expense claim be reimbursed?\nOptions:\n"
    + "\n".join(f"{k}: {v}" for k, v in options.items())
)

res_s1 = engine.infer(prompt, options, mode="tractus-decision")  # Pure System 1 (0 reasoning tokens)
res_dm = engine.infer(prompt, options, mode="tractus")           # Joint Dual-Mode (delta_z <= e and p_max < 0.80)
res_go = engine.infer(prompt, options, mode="go")                # Gap-Only (GO: delta_z <= e)
print(res_s1.chosen_slot, res_dm.chosen_slot, res_go.chosen_slot)
```

### Standalone `transformers` Single-Pass + Routing Signals (Zero Extra Dependencies)

```python
# Requires: pip install torch transformers
import math
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Ethan33X/Tractus-decision-0.8B"

device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
dtype = torch.bfloat16 if device == "cuda" else torch.float32
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device).eval()

state = "My integration keeps failing with a 401 error since we rotated our API key this morning."
question = "Which support queue should handle this request?"
options = {
    "A": "Billing and subscription invoices",
    "B": "Technical API authentication support",
    "C": "New enterprise sales inquiries",
    "D": "Account closure and retention",
}

messages = [
    {"role": "system", "content": "You are a decision engine. Read the state, then answer the question by replying with exactly one option key from the list. Do not explain."},
    {"role": "user", "content": f"State:\n{state}\n\nQuestion:\n{question}\n\nOptions:\n" + "\n".join(f"{k}: {v}" for k, v in options.items()) + "\n\nReply with exactly one option key."},
]

try:
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
except TypeError:
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

keys = list(options)
key_ids = []
for k in keys:
    ids = tokenizer.encode(k, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"Option key {k!r} must map to a single token, got {ids}.")
    key_ids.append(ids[0])
if len(set(key_ids)) != len(key_ids):
    raise ValueError("Option keys must map to distinct token IDs.")

with torch.inference_mode():
    terminal_logits = model(input_ids=inputs["input_ids"], logits_to_keep=1).logits[0, -1]

# Thermostasis: Optional Binary Prior Shift (z_0=0 here) -> Softcap (C=30.0) -> Zero-Sum Centering -> 2D Analytic e-Thermostat
capped = [30.0 * math.tanh(terminal_logits[tid].item() / 30.0) for tid in key_ids]
mean_z = sum(capped) / len(capped)
centered = [v - mean_z for v in capped]
s = sorted(centered, reverse=True)
dz = max(0.0, s[0] - s[1])
s_rival = math.log1p(sum(math.exp(z - s[1]) for z in s[2:])) if len(s) > 2 else 0.0
eff_gap = dz + math.exp(-1.0) * s_rival / (1.0 + math.exp(-(dz - s_rival)))
temp = math.exp(-1.0) + 1.0 / (1.0 + math.exp(-(math.e - eff_gap)))
exp_w = [math.exp((v - max(centered)) / temp) for v in centered]
raw_probs = {k: w / sum(exp_w) for k, w in zip(keys, exp_w)}
chosen = max(raw_probs, key=raw_probs.get)
probs = {k: round(p, 4) for k, p in raw_probs.items()}

# Routing signals for Tractus (Joint Dual-Mode) and GO (Gap-Only)
escalate_joint = (dz <= math.e) and (raw_probs[chosen] < 0.80)
escalate_go = dz <= math.e
print(f"Selected: {chosen} | Probs: {probs} | delta_z={dz:.3f} | escalate(Joint)={escalate_joint} | escalate(GO)={escalate_go}")
```

---

## 4. License & Commercial Grant

Copyright (c) 2026 Ethan Xie (Shaocong Xie). All rights reserved.
Licensed under the **Modified MIT License** (see [`LICENSE`](./LICENSE)):

- **SME & Developer Commercial Grant**: Free under MIT terms for self-hosted/product embedding when consolidated group trailing 12-month revenue across You and all Affiliates is **<= $10M USD** and consolidated MAU is **<= 10M** (requires prominent `"Powered by Tractus"` UI attribution above **$1M USD** product revenue or **1M MAU**).
- **Commercial Scale & MaaS Thresholds**: Requires a separate commercial license (`xieshaocongethan@gmail.com`) prior to deployment if (a) consolidated group trailing 12-month revenue exceeds **$10M USD** or **10M MAU**, or (b) commercial **MaaS / hosted inference or fine-tuning API** trailing 12-month revenue exceeds **$100K USD**.
- **Beneficiary Attribution & Anti-Circumvention**: Dedicated client deployments inherit the ultimate production beneficiary's consolidated group metrics; entity splitting or proxy wrappers terminate rights across all Affiliates. Preserves upstream `Qwen/Qwen3.5-Base` **Apache License 2.0** notice in [`LICENSE`](./LICENSE).

---

## 5. Citation

```bibtex
@misc{xie2026tractus,
  title         = {Tractus: Fast Dual-Mode Decision Foundation Models with Temperature-Guided Deliberation},
  author        = {Xie, Shaocong and Fang, Zhiming},
  year          = {2026},
  eprint        = {2611.40633},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2611.40633},
  note          = {Code: \url{https://github.com/XieShaocong33Ethan/Tractus}; Decision Index 0.3 Deliverables: \url{https://huggingface.co/datasets/Ethan33X/tractus-decision-index-0.3}}
}
```
