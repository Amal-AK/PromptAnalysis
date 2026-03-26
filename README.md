# Replication Package — *When Under-Specified Prompts Write Correct Code*

> **When Under-Specified Prompts Write Correct Code: An Exploratory Study on How Prompt Wording and Structure Relates to Code Correctness in LLM-based Code Generation**

This repository contains the full replication package for the paper: datasets, mutation files, inference results for all 10 evaluated models, analysis scripts, and generated figures.

---

## Overview

We study how three types of controlled prompt mutations affect code-generation correctness across two benchmarks (HumanEval, LiveCodeBench) and 10 LLMs ranging from 6B to frontier API models.

**Mutation types:**
| ID | Name | What it does |
|----|------|--------------|
| LV | Lexical Vagueness | Renames variables/functions, generalises terminology, removes type annotations |
| SF | Syntax & Formatting | Alters indentation, spacing, and code formatting in examples |
| US | Underspecification | Removes constraints, examples, or explicit algorithm descriptions |

**Key findings:**
- LV/US mutations substantially degrade correctness on HumanEval but have near-zero net effect on LiveCodeBench, due to structural redundancy across descriptions, constraints, examples, and I/O conventions.
- Prompt defects can *improve* correctness: in LiveCodeBench, mutations that break misleading lexical cues trigger correctness gains that counterbalance degradations.
- Manually identified root causes include disruption of over-fitted terminology, removal of misleading constraints, and elimination of spurious identifier triggers.

---

## Repository Structure

```
.
├── datasets/                        # Original benchmarks
│   ├── humanEval/                   #   HumanEval (164 problems)
│   ├── mbpp/                        #   MBPP (~900 problems)
│   └── livecodebench/               #   LiveCodeBench (1 000 problems)
│
├── mutations/                       # Mutated datasets with embedded test harnesses
│   ├── humanEval_lv_with_tests.jsonl
│   ├── humanEval_LV_restored_fname_with_tests.jsonl   # ablation: original function names kept
│   ├── humanEval_SF_with_tests.jsonl
│   ├── HumanEval_US_with_tests.jsonl
│   ├── livecodebench_{LV,SF,US}_with_tests.jsonl
│   └── mbpp_{LV,SF}_with_tests.jsonl
│
├── inference_results/               # Pre-computed evaluation results (all models)
│   ├── all_metrics.csv              #   Aggregate Pass@1/Exec%/FP% for every combination
│   ├── claude/                      #   claude-sonnet-4-20250514
│   ├── openai/                      #   gpt-5-mini
│   ├── large_models/                #   StarCoder2-15B, CodeLlama-34B, DeepSeek-33B,
│   │                                #   Codestral-22B, Qwen2.5-Coder-32B
│   ├── small_models/                #   CodeLlama-7B, DeepSeek-6.7B, Qwen2.5-Coder-7B
│   └── lv_function_renamed/         #   Ablation: LV with original function names restored
│
├── Data_analysis/                   # Analysis scripts and pre-computed outputs
│   ├── semantic_distance_vs_effect.py
│   ├── plot_semantic_distance_clean.py
│   ├── semantic_dist_he_records.json
│   ├── semantic_dist_lcb_records.json
│   ├── coverage_f2p_lcb.json
│   ├── coverage_lcb_comparison.json
│   ├── *_flip_analysis_all_models.json
│   └── *.tex                        #   Publication-ready LaTeX tables
│
├── figures/                         # Paper figures (PNG)
│   ├── rq1_fig5_heatmap_he_lcb.png
│   ├── semantic_distance_vs_effect_per_model.png
│   └── attention_distribution.png
│
├── main_inference.py                # Multi-GPU HF inference (open-source models)
├── claude_inference.py              # Anthropic Batch API inference
├── openai_api_inference.py          # OpenAI Batch API inference
├── generate_mutants.py              # Mutation generation via OpenAI Batch API
├── mutation_judge.py                # LLM judge for mutation quality
├── attention_analysis.py            # Token-level attention analysis
├── measure_f2p_coverage.py          # Test coverage analysis for flip cases
├── utilities.py                     # Shared helpers
├── datasets/get_livecodebench.py    # Download LiveCodeBench from HF Hub
│
├── run_inference.sh                 # Run small open-source models
├── run_claude_inference.sh          # Run Claude on all datasets
├── run_openai_inference.sh          # Run GPT-5-mini on all datasets
├── run_claude_lv_restored_fname.sh  # Ablation: Claude with restored function names
└── run_gpt_lv_restored_fname.sh     # Ablation: GPT with restored function names
```

---

## Setup

### Requirements

Python 3.10+ is recommended.

```bash
pip install -r requirements.txt
```

### API Keys

Set the following environment variables as needed:

```bash
export ANTHROPIC_API_KEY=sk-ant-...   # for claude_inference.py
export OPENAI_API_KEY=sk-...          # for openai_api_inference.py and generate_mutants.py
export HF_TOKEN=hf_...                # for gated HF models (optional)
```

### Hardware

- **Open-source models (7B):** single GPU with ≥24 GB VRAM (e.g. A100 40GB)
- **Open-source models (15–34B):** 2–4× A100 80GB (multi-GPU via `--gpus 0,1,...`)
- **API models (Claude, GPT):** CPU only; batch jobs are submitted and polled

---

## Reproducing Results

All inference results are pre-computed in `inference_results/`. The steps below describe how to reproduce them from scratch.

### Step 1 — Generate mutations *(optional, mutations already provided)*

Mutations are pre-generated in `mutations/` and `datasets/`. To regenerate:

```bash
export OPENAI_API_KEY=sk-...
python generate_mutants.py   # edit INPUT_FILE / OUTPUT_FILE constants as needed
```

### Step 2 — Run inference

**Open-source models (HF):**
```bash
bash run_inference.sh          # small models (7B) on HumanEval LV
```

Or directly:
```bash
python main_inference.py \
    --modelNames "Qwen/Qwen2.5-Coder-7B-Instruct" \
    --inputFiles "./mutations/humanEval_lv_with_tests.jsonl" \
    --outputDir  "./inference_results/small_models" \
    --maxNewTokens 512 --timeout 50 --gpus 0 --seed 42
```

**Claude:**
```bash
bash run_claude_inference.sh   # submits Anthropic Batch jobs, polls, evaluates
```

**GPT-5-mini:**
```bash
bash run_openai_inference.sh   # submits OpenAI Batch jobs, polls, evaluates
```

**Ablation (LV with original function names):**
```bash
bash run_claude_lv_restored_fname.sh
bash run_gpt_lv_restored_fname.sh
```

### Step 3 — Analysis and figures

**Semantic distance vs. effect size (Figure in paper):**
```bash
python Data_analysis/semantic_distance_vs_effect.py
# outputs: Data_analysis/semantic_dist_{he,lcb}_records.json
python Data_analysis/plot_semantic_distance_clean.py
# outputs: figures/semantic_distance_vs_effect_per_model.png
```

**Test coverage analysis for F→P flip cases:**
```bash
python measure_f2p_coverage.py --lcb-only \
    --output Data_analysis/coverage_f2p_lcb.json
```

**Attention analysis:**
```bash
python attention_analysis.py
# outputs: figures/attention_distribution.png
# requires GPUs; caches per-model results in attention_results/
```

**Aggregate metrics:**
```bash
# inference_results/all_metrics.csv is produced automatically by each inference script
# To view:
python -c "import pandas as pd; print(pd.read_csv('inference_results/all_metrics.csv').to_string())"
```

---

## Data Format

### Mutation files (`mutations/*.jsonl`)

Each line is a JSON object:

| Field | Description |
|-------|-------------|
| `task_id` | Original benchmark ID (e.g. `HumanEval/42`) |
| `prompt` | Mutated natural-language prompt fed to the model |
| `original_prompt` | Unmodified original prompt |
| `mutation_type` | `LV`, `SF`, or `US` |
| `applicable` | `true` if the mutation was judged applicable by the LLM judge |
| `entry_point` | Function name to be implemented |
| `test` | Test harness string (executable Python) |
| `canonical_solution` | Reference solution |

### Inference result files (`inference_results/**/*.json`)

Each file is a JSON array. Each element contains:

| Field | Description |
|-------|-------------|
| `task_id` | Benchmark problem ID |
| `GeneratedCode` | Extracted code from the model's response |
| `GeneratedResponse` | Full raw model output |
| `Eval_Status` | `pass`, `fail`, or `error` |
| `Pass@1` | Boolean — did the generated code pass all tests? |
| `n_Tests` | Number of test cases |
| `Tests_Passed` | Number of test cases passed |
| `F2P` | `true` if this problem flipped from Fail (original) to Pass (mutated) |
| `P2F` | `true` if this problem flipped from Pass (original) to Fail (mutated) |

### Aggregate metrics (`inference_results/all_metrics.csv`)

| Column | Description |
|--------|-------------|
| `Model` | Model identifier |
| `Dataset` | `HumanEval`, `mbpp`, or `livecodebench` |
| `Mutation` | `Orig`, `LV`, `SF`, or `US` |
| `Samples` | Number of problems evaluated |
| `Pass@1` | Pass@1 (%) |
| `Exec%` | Execution rate (%) — problems where code ran without syntax/runtime errors |
| `FP%` | False-positive rate (%) — F→P flips as % of originally-failing problems |
| `File` | Path to the raw result JSON |

---

## Models Evaluated

| Model | Size | Type | Script |
|-------|------|------|--------|
| `claude-sonnet-4-20250514` | — | API | `claude_inference.py` |
| `gpt-5-mini` | — | API | `openai_api_inference.py` |
| `Qwen/Qwen2.5-Coder-32B-Instruct` | 32B | Open | `main_inference.py` |
| `Qwen/Qwen2.5-Coder-7B-Instruct` | 7B | Open | `main_inference.py` |
| `bigcode/starcoder2-15b-instruct-v0.1` | 15B | Open | `main_inference.py` |
| `codellama/CodeLlama-34b-Instruct-hf` | 34B | Open | `main_inference.py` |
| `codellama/CodeLlama-7b-Instruct-hf` | 7B | Open | `main_inference.py` |
| `deepseek-ai/deepseek-coder-33b-instruct` | 33B | Open | `main_inference.py` |
| `deepseek-ai/deepseek-coder-6.7b-instruct` | 6.7B | Open | `main_inference.py` |
| `mistralai/Codestral-22B-v0.1` | 22B | Open | `main_inference.py` |

---

## License

The code in this repository is released under the MIT License.
Dataset files retain the licenses of their original sources (HumanEval: MIT; MBPP: CC-BY-4.0; LiveCodeBench: see upstream repo).
