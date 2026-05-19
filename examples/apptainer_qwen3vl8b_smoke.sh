#!/usr/bin/env bash
set -euo pipefail

# Run Qwen3-VL-8B inside an Apptainer/Singularity vLLM image.
# Required inputs:
#   SIF: path to the vLLM .sif image
#   DATA_ZIP: path to fika-bench-testset-v1.1-redacted.zip
#   MODEL_PATH: model path inside the container
#
# Example:
#   SIF=/home/user/vllm-openai.sif \
#   DATA_ZIP=/path/to/fika-bench-testset-v1.1-redacted.zip \
#   HF_CACHE_DIR=/path/to/.cache/huggingface \
#   MODEL_PATH=/hf_cache/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/<revision> \
#   GPU=0 \
#   bash examples/apptainer_qwen3vl8b_smoke.sh
#
# Full run:
#   LIMIT=0 OUT_DIR=results/qwen3vl8b_apptainer_full bash examples/apptainer_qwen3vl8b_smoke.sh
#
# Full run with the original judge setting:
#   LIMIT=0 RUN_JUDGE=1 JUDGE_API_KEY=... bash examples/apptainer_qwen3vl8b_smoke.sh

SIF="${SIF:?Set SIF to the vLLM .sif image path.}"
DATA_ZIP="${DATA_ZIP:?Set DATA_ZIP to fika-bench-testset-v1.1-redacted.zip.}"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the model path inside the container.}"
GPU="${GPU:-0}"
HF_CACHE_DIR="${HF_CACHE_DIR:-$HOME/.cache/huggingface}"
LIMIT="${LIMIT:-1}"
OUT_DIR="${OUT_DIR:-results/qwen3vl8b_apptainer_smoke}"
MAX_PIXELS="${MAX_PIXELS:-802816}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"
RUN_JUDGE="${RUN_JUDGE:-0}"
JUDGE_BASE_URL="${JUDGE_BASE_URL:-https://aihubmix.com/v1}"
JUDGE_MODEL="${JUDGE_MODEL:-gpt-5-mini}"
JUDGE_API_KEY="${JUDGE_API_KEY:-}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ZIP_DIR="$(cd "$(dirname "$DATA_ZIP")" && pwd)"
DATA_ZIP_NAME="$(basename "$DATA_ZIP")"

CUDA_VISIBLE_DEVICES="$GPU" \
APPTAINERENV_CUDA_VISIBLE_DEVICES="$GPU" \
APPTAINERENV_FIKA_DATA_ZIP_NAME="$DATA_ZIP_NAME" \
APPTAINERENV_FIKA_MODEL_PATH="$MODEL_PATH" \
APPTAINERENV_FIKA_LIMIT="$LIMIT" \
APPTAINERENV_FIKA_OUT_DIR="$OUT_DIR" \
APPTAINERENV_FIKA_MAX_PIXELS="$MAX_PIXELS" \
APPTAINERENV_FIKA_MAX_NEW_TOKENS="$MAX_NEW_TOKENS" \
APPTAINERENV_FIKA_RUN_JUDGE="$RUN_JUDGE" \
APPTAINERENV_JUDGE_BASE_URL="$JUDGE_BASE_URL" \
APPTAINERENV_JUDGE_MODEL="$JUDGE_MODEL" \
APPTAINERENV_JUDGE_API_KEY="$JUDGE_API_KEY" \
apptainer exec --nv \
  --bind "${REPO_ROOT}:/workspace" \
  --bind "${DATA_ZIP_DIR}:/mnt/fika_release:ro" \
  --bind "${HF_CACHE_DIR}:/hf_cache:ro" \
  "$SIF" \
  bash -lc '
    set -euo pipefail
    cd /workspace
    python3 -m pip install --user -r requirements.txt
    if [ ! -f data/manifest.jsonl ]; then
      python3 -m zipfile -e "/mnt/fika_release/${FIKA_DATA_ZIP_NAME}" .
    fi
    judge_args=()
    if [ "${FIKA_RUN_JUDGE}" = "1" ]; then
      judge_args=(
        --judge
        --judge-base-url "${JUDGE_BASE_URL}"
        --judge-model "${JUDGE_MODEL}"
      )
    fi
    python3 scripts/run_local_transformers_eval.py \
      --model-path "${FIKA_MODEL_PATH}" \
      --model Qwen3-VL-8B-Instruct \
      --out-dir "${FIKA_OUT_DIR}" \
      --limit "${FIKA_LIMIT}" \
      --max-pixels "${FIKA_MAX_PIXELS}" \
      --max-new-tokens "${FIKA_MAX_NEW_TOKENS}" \
      --stop-after-first-json \
      --resume \
      --rerun-failed \
      "${judge_args[@]}"
  '
