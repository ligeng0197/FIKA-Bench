#!/usr/bin/env bash
set -euo pipefail

python3 scripts/run_opencode_eval.py \
  --opencode-bin opencode \
  --config configs/opencode.example.json \
  --model vllm-local/Qwen/Qwen3-VL-8B-Instruct-FP8 \
  --timeout-sec 300 \
  --resume
