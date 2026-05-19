#!/usr/bin/env bash
set -euo pipefail

python3 scripts/make_agent_manifest.py
bash scripts/setup_openclaw_workspace.sh workspaces/openclaw

OPENCLAW_DIST="${OPENCLAW_DIST:-$(npm root -g)/openclaw/dist}"

node scripts/run_openclaw_eval.mjs \
  --manifest data/agent_manifest.jsonl \
  --config configs/openclaw.example.json \
  --workspace workspaces/openclaw \
  --output-dir results/openclaw_qwen3vl8b_8010 \
  --mode openclaw_qwen3vl8b_formal2_8010 \
  --skills local-web-search,reverse-image-search \
  --openclaw-dist "${OPENCLAW_DIST}" \
  --timeout-ms 240000 \
  --concurrency 1 \
  --max-tool-steps 20 \
  --rate-limit-retries 3 \
  --rate-limit-retry-delay-ms 60000 \
  --empty-prediction-retries 0
