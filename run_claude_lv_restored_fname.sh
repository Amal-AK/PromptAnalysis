#!/usr/bin/env bash
set -eu

OUTPUT_DIR=./inference_results/lv_function_renamed/claude_lv_function_renamed
LOG_DIR=./logs
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"

LOG="$LOG_DIR/claude_lv_restored_fname_$(date +%Y%m%d_%H%M%S).log"

echo "Running claude-sonnet-4-20250514 on HumanEval LV (restored function names)..."
echo "Log: $LOG"

python claude_inference.py \
  --model      claude-sonnet-4-20250514 \
  --inputFiles ./mutations/humanEval_LV_restored_fname_with_tests.jsonl \
  --outputDir  "$OUTPUT_DIR" \
  --maxTokens  2048 \
  --timeout    50 \
  2>&1 | tee "$LOG"
