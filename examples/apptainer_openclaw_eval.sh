#!/usr/bin/env bash
set -euo pipefail

# Run the OpenClaw benchmark driver inside an Apptainer/Singularity vLLM image.
# The image is kept read-only. Node.js, npm packages, and OpenClaw runtime state
# are installed into OPENCLAW_RUNTIME_DIR, which is bind-mounted into the
# container.
#
# Required:
#   A vLLM Apptainer/Singularity image. Either set SIF or place
#   vllm-openai.sif in the repository root, the parent directory, or
#   ../containers/.
#
# Optional:
#   DATA_ZIP: dataset zip. Used only when data/manifest.jsonl is missing.
#     If unset, the script searches common repo-adjacent release paths.
#   PICS_DEPS_DIR: optional offline Python deps directory containing
#     PicImageSearch; useful on clusters without internet access. If unset, the
#     script searches repo-adjacent .deps directories and then falls back to pip.
#
# Typical use after the vLLM server is running on http://127.0.0.1:8010/v1:
#   SIF=/path/to/vllm-openai.sif bash examples/apptainer_openclaw_eval.sh
#
# Set LIMIT=0 for the full 311-sample run.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATASET_ZIP_NAMES=()
if [[ -n "${DATASET_ZIP_NAME:-}" ]]; then
  DATASET_ZIP_NAMES+=("${DATASET_ZIP_NAME}")
fi
DATASET_ZIP_NAMES+=(
  "fika-bench-testset.zip"
  "fika-bench-testset-v1.1-redacted.zip"
)

find_first_file() {
  local item
  for item in "$@"; do
    if [[ -n "${item}" && -f "${item}" ]]; then
      readlink -f "${item}"
      return 0
    fi
  done
  return 1
}

resolve_sif() {
  if [[ -n "${SIF:-}" ]]; then
    if [[ -f "${SIF}" ]]; then
      readlink -f "${SIF}"
    else
      printf '%s\n' "${SIF}"
    fi
    return 0
  fi
  find_first_file \
    "${REPO_ROOT}/vllm-openai.sif" \
    "${REPO_ROOT}/../vllm-openai.sif" \
    "${REPO_ROOT}/containers/vllm-openai.sif" \
    "${REPO_ROOT}/../containers/vllm-openai.sif" \
    "${PWD}/vllm-openai.sif" \
    "${REPO_ROOT}/vllm-nightly.sif" \
    "${REPO_ROOT}/../vllm-nightly.sif" \
    "${REPO_ROOT}/containers/vllm-nightly.sif" \
    "${REPO_ROOT}/../containers/vllm-nightly.sif" \
    "${PWD}/vllm-nightly.sif"
}

resolve_data_zip() {
  if [[ -n "${DATA_ZIP:-}" ]]; then
    if [[ -f "${DATA_ZIP}" ]]; then
      readlink -f "${DATA_ZIP}"
    else
      printf '%s\n' "${DATA_ZIP}"
    fi
    return 0
  fi
  local name
  local candidates=()
  for name in "${DATASET_ZIP_NAMES[@]}"; do
    candidates+=(
      "${REPO_ROOT}/${name}"
      "${REPO_ROOT}/data/${name}"
      "${REPO_ROOT}/release/${name}"
      "${REPO_ROOT}/../${name}"
      "${REPO_ROOT}/../release/${name}"
      "${REPO_ROOT}/../../release/${name}"
    )
  done
  find_first_file "${candidates[@]}"
}

resolve_pics_deps_dir() {
  if [[ -n "${PICS_DEPS_DIR:-}" ]]; then
    if [[ -d "${PICS_DEPS_DIR}" ]]; then
      readlink -f "${PICS_DEPS_DIR}"
    else
      printf '%s\n' "${PICS_DEPS_DIR}"
    fi
    return 0
  fi
  local item
  for item in \
    "${REPO_ROOT}/.deps" \
    "${REPO_ROOT}/../.deps" \
    "${REPO_ROOT}/../../.deps"; do
    if [[ -d "${item}/PicImageSearch" ]]; then
      readlink -f "${item}"
      return 0
    fi
  done
  return 1
}

SIF="$(resolve_sif || true)"
if [[ -z "${SIF}" ]]; then
  echo "Set SIF=/path/to/vllm-openai.sif or run: bash examples/build_vllm_sif.sh" >&2
  exit 1
fi

DATA_ZIP="${DATA_ZIP:-}"
PICS_DEPS_DIR="${PICS_DEPS_DIR:-}"
DATA_ZIP="$(resolve_data_zip || true)"
PICS_DEPS_DIR="$(resolve_pics_deps_dir || true)"

NODE_VERSION="${NODE_VERSION:-22.22.1}"
OPENCLAW_VERSION="${OPENCLAW_VERSION:-2026.3.13}"
OPENCLAW_RUNTIME_DIR="${OPENCLAW_RUNTIME_DIR:-${REPO_ROOT}/runtime_cache/openclaw_apptainer}"

MANIFEST="${MANIFEST:-data/agent_manifest.jsonl}"
CONFIG="${CONFIG:-configs/openclaw.example.json}"
WORKSPACE="${WORKSPACE:-workspaces/openclaw}"
OUT_DIR="${OUT_DIR:-results/openclaw_qwen3vl8b_8010_apptainer}"
MODE="${MODE:-openclaw_qwen3vl8b_formal2_8010}"
SKILLS="${SKILLS:-local-web-search,reverse-image-search}"
TIMEOUT_MS="${TIMEOUT_MS:-240000}"
CONCURRENCY="${CONCURRENCY:-1}"
LIMIT="${LIMIT:-1}"
MAX_TOOL_STEPS="${MAX_TOOL_STEPS:-20}"
RATE_LIMIT_RETRIES="${RATE_LIMIT_RETRIES:-3}"
RATE_LIMIT_RETRY_DELAY_MS="${RATE_LIMIT_RETRY_DELAY_MS:-60000}"
EMPTY_PREDICTION_RETRIES="${EMPTY_PREDICTION_RETRIES:-0}"

mkdir -p "${OPENCLAW_RUNTIME_DIR}"

bind_args=(
  --bind "${REPO_ROOT}:/workspace"
  --bind "${OPENCLAW_RUNTIME_DIR}:/opt/openclaw_runtime"
)

if [[ -n "${DATA_ZIP}" ]]; then
  if [[ ! -f "${DATA_ZIP}" ]]; then
    echo "DATA_ZIP does not exist: ${DATA_ZIP}" >&2
    exit 1
  fi
  bind_args+=(--bind "${DATA_ZIP}:/mnt/fika_dataset.zip:ro")
fi

if [[ -n "${PICS_DEPS_DIR}" ]]; then
  if [[ ! -d "${PICS_DEPS_DIR}" ]]; then
    echo "PICS_DEPS_DIR does not exist: ${PICS_DEPS_DIR}" >&2
    exit 1
  fi
  bind_args+=(--bind "${PICS_DEPS_DIR}:/workspace/.deps:ro")
fi

if command -v git >/dev/null 2>&1; then
  bind_args+=(--bind "$(command -v git):/usr/bin/git:ro")
  if git_exec_path="$(git --exec-path 2>/dev/null)" && [[ -d "${git_exec_path}" ]]; then
    bind_args+=(--bind "${git_exec_path}:${git_exec_path}:ro")
  fi
fi

{
  echo "Resolved OpenClaw Apptainer config:"
  echo "  SIF=${SIF}"
  echo "  DATA_ZIP=${DATA_ZIP:-<already extracted or not found>}"
  echo "  PICS_DEPS_DIR=${PICS_DEPS_DIR:-<pip install fallback>}"
  echo "  OPENCLAW_RUNTIME_DIR=${OPENCLAW_RUNTIME_DIR}"
  echo "  LIMIT=${LIMIT}"
  echo "  OUT_DIR=${OUT_DIR}"
} >&2

apptainer exec --nv \
  "${bind_args[@]}" \
  "${SIF}" \
  bash -lc "
set -euo pipefail

export HOME=/opt/openclaw_runtime/home
mkdir -p \"\$HOME\"

NODE_DIR=/opt/openclaw_runtime/node-v${NODE_VERSION}-linux-x64
if [ ! -x \"\${NODE_DIR}/bin/node\" ]; then
  cd /opt/openclaw_runtime
  curl -L -o node-v${NODE_VERSION}-linux-x64.tar.xz \
    https://nodejs.org/dist/v${NODE_VERSION}/node-v${NODE_VERSION}-linux-x64.tar.xz
  tar -xf node-v${NODE_VERSION}-linux-x64.tar.xz
fi

export PATH=\"/opt/openclaw_runtime/npm-global/bin:\${NODE_DIR}/bin:\$PATH\"
export npm_config_prefix=/opt/openclaw_runtime/npm-global
export npm_config_cache=/opt/openclaw_runtime/npm-cache
mkdir -p \"\$npm_config_prefix\" \"\$npm_config_cache\"

if [ ! -d /opt/openclaw_runtime/npm-global/lib/node_modules/openclaw ]; then
  if ! command -v git >/dev/null 2>&1; then
    echo 'git is required for npm to install OpenClaw dependencies. Install git on the host or pre-populate OPENCLAW_RUNTIME_DIR.' >&2
    exit 1
  fi
  npm install -g openclaw@${OPENCLAW_VERSION}
fi

export OPENCLAW_DIST=/opt/openclaw_runtime/npm-global/lib/node_modules/openclaw/dist

cd /workspace
if [ ! -f data/manifest.jsonl ]; then
  if [ -f /mnt/fika_dataset.zip ]; then
    python3 -m zipfile -e /mnt/fika_dataset.zip .
  else
    echo 'Dataset is missing. Extract it under data/ or set DATA_ZIP.' >&2
    exit 1
  fi
fi

python3 scripts/make_agent_manifest.py
bash scripts/setup_openclaw_workspace.sh ${WORKSPACE}

node scripts/run_openclaw_eval.mjs \
  --manifest ${MANIFEST} \
  --config ${CONFIG} \
  --workspace ${WORKSPACE} \
  --output-dir ${OUT_DIR} \
  --mode ${MODE} \
  --skills ${SKILLS} \
  --openclaw-dist \"\$OPENCLAW_DIST\" \
  --timeout-ms ${TIMEOUT_MS} \
  --concurrency ${CONCURRENCY} \
  --limit ${LIMIT} \
  --max-tool-steps ${MAX_TOOL_STEPS} \
  --rate-limit-retries ${RATE_LIMIT_RETRIES} \
  --rate-limit-retry-delay-ms ${RATE_LIMIT_RETRY_DELAY_MS} \
  --empty-prediction-retries ${EMPTY_PREDICTION_RETRIES}
"
