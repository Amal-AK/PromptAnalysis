#!/usr/bin/env bash
set -eu

OUTPUT_DIR=./inference_results/lv_function_renamed/api_lv_function_renamed
LOG_DIR=./logs
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"

LOG="$LOG_DIR/api_lv_restored_fname_$(date +%Y%m%d_%H%M%S).log"

echo "Running gpt-5-mini on HumanEval LV (restored function names)..."
echo "Log: $LOG"

python openai_api_inference.py \
  --model      gpt-5-mini \
  --inputFiles ./mutations/humanEval_LV_restored_fname_with_tests.jsonl \
  --outputDir  "$OUTPUT_DIR" \
  --maxTokens  2048 \
  --timeout    50 \
  2>&1 | tee "$LOG"
