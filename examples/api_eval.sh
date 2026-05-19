#!/usr/bin/env bash
set -euo pipefail

python3 scripts/run_api_eval.py \
  --model gpt-5-mini \
  --base-url "${OPENAI_BASE_URL}" \
  --api-key "${OPENAI_API_KEY}" \
  --judge \
  --judge-base-url "${JUDGE_BASE_URL:-$OPENAI_BASE_URL}" \
  --judge-api-key "${JUDGE_API_KEY:-$OPENAI_API_KEY}" \
  --judge-model "${JUDGE_MODEL:-gpt-5-mini}" \
  --concurrency 4 \
  --api-image-max-long-side 1600 \
  --resume
