#!/usr/bin/env bash
set -euo pipefail

python3 scripts/run_local_transformers_eval.py \
  --model-path /path/to/Qwen3-VL-8B-Instruct-FP8 \
  --model Qwen3-VL-8B-Instruct-FP8 \
  --max-pixels 262144 \
  --judge \
  --judge-base-url "${JUDGE_BASE_URL}" \
  --judge-api-key "${JUDGE_API_KEY}" \
  --judge-model "${JUDGE_MODEL:-gpt-5-mini}" \
  --resume
