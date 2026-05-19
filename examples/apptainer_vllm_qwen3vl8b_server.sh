#!/usr/bin/env bash
set -euo pipefail

# Start an OpenAI-compatible vLLM server for the OpenClaw/OpenCode agent runs.
# This mirrors the Qwen3-VL-8B service used by the benchmark reproduction.
#
# Required:
#   A vLLM Apptainer/Singularity image. Either set SIF or place
#   vllm-openai.sif in the repository root, the parent directory, or
#   ../containers/.
#
# Optional:
#   MODEL_PATH: model path inside the container. If unset, the script looks for
#     Qwen/Qwen3-VL-8B-Instruct-FP8 in the HuggingFace cache and builds the
#     /hf_cache/... container path automatically.
#   HF_CACHE_DIR: HuggingFace cache root. Defaults to HF_HOME when set, then
#     ~/.cache/huggingface, then repo-adjacent hf_cache directories.
#
# Typical use:
#   SIF=/path/to/vllm-openai.sif \
#   GPU=0 PORT=8010 \
#   bash examples/apptainer_vllm_qwen3vl8b_server.sh
#
# The historical OpenClaw Qwen3-VL-8B run was served with vLLM using
# --max-model-len 90000 without explicit multimodal image-count or max_pixels
# caps. Keep MAX_PIXELS and LIMIT_MM_PER_PROMPT unset for that setting; set them
# only for lower-memory smoke tests.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
MODEL_CACHE_NAME="${MODEL_CACHE_NAME:-models--Qwen--Qwen3-VL-8B-Instruct-FP8}"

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

resolve_hf_cache_dir() {
  local candidates=()
  local item
  if [[ -n "${HF_CACHE_DIR:-}" ]]; then
    candidates+=("${HF_CACHE_DIR}")
  fi
  if [[ -n "${HF_HOME:-}" ]]; then
    candidates+=("${HF_HOME}")
  fi
  if [[ -n "${HUGGINGFACE_HUB_CACHE:-}" ]]; then
    if [[ "$(basename "${HUGGINGFACE_HUB_CACHE}")" == "hub" ]]; then
      candidates+=("$(dirname "${HUGGINGFACE_HUB_CACHE}")")
    fi
    candidates+=("${HUGGINGFACE_HUB_CACHE}")
  fi
  candidates+=(
    "${HOME}/.cache/huggingface"
    "${REPO_ROOT}/hf_cache"
    "${REPO_ROOT}/../hf_cache"
  )

  for item in "${candidates[@]}"; do
    if [[ -n "${item}" && -d "${item}/hub/${MODEL_CACHE_NAME}/snapshots" ]]; then
      readlink -f "${item}"
      return 0
    fi
  done

  if [[ -n "${HF_CACHE_DIR:-}" ]]; then
    printf '%s\n' "${HF_CACHE_DIR}"
  elif [[ -n "${HF_HOME:-}" ]]; then
    printf '%s\n' "${HF_HOME}"
  else
    printf '%s\n' "${HOME}/.cache/huggingface"
  fi
}

resolve_model_path() {
  if [[ -n "${MODEL_PATH:-}" ]]; then
    printf '%s\n' "${MODEL_PATH}"
    return 0
  fi

  local snapshot_root="${HF_CACHE_DIR}/hub/${MODEL_CACHE_NAME}/snapshots"
  if [[ ! -d "${snapshot_root}" ]]; then
    echo "Could not find ${MODEL_CACHE_NAME} under ${HF_CACHE_DIR}/hub." >&2
    echo "Set HF_CACHE_DIR to the HuggingFace cache root or set MODEL_PATH explicitly." >&2
    exit 1
  fi

  local snapshot
  snapshot="$(find "${snapshot_root}" -mindepth 1 -maxdepth 1 -type d | sort | tail -n 1)"
  if [[ -z "${snapshot}" ]]; then
    echo "No snapshots found under ${snapshot_root}." >&2
    exit 1
  fi

  printf '/hf_cache/hub/%s/snapshots/%s\n' "${MODEL_CACHE_NAME}" "$(basename "${snapshot}")"
}

SIF="$(resolve_sif || true)"
if [[ -z "${SIF}" ]]; then
  echo "Set SIF=/path/to/vllm-openai.sif or run: bash examples/build_vllm_sif.sh" >&2
  exit 1
fi

HF_CACHE_DIR="$(resolve_hf_cache_dir)"
MODEL_PATH="$(resolve_model_path)"
GPU="${GPU:-0}"
PORT="${PORT:-8010}"
HOST="${HOST:-127.0.0.1}"
HOST_CACHE_DIR="${HOST_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}}"
mkdir -p "${HOST_CACHE_DIR}"
HOST_CACHE_DIR="$(readlink -f "${HOST_CACHE_DIR}")"
CONTAINER_CACHE_DIR="${CONTAINER_CACHE_DIR:-$HOME/.cache}"
RUNTIME_CACHE_DIR="${RUNTIME_CACHE_DIR:-$(pwd)/runtime_cache/vllm_${PORT}}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen/Qwen3-VL-8B-Instruct-FP8}"
MAX_PIXELS="${MAX_PIXELS:-}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-90000}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.8}"
DATA_PARALLEL_SIZE="${DATA_PARALLEL_SIZE:-1}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
LIMIT_MM_PER_PROMPT="${LIMIT_MM_PER_PROMPT:-}"
ENABLE_AUTO_TOOL_CHOICE="${ENABLE_AUTO_TOOL_CHOICE:-1}"
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-hermes}"

mkdir -p "${HOST_CACHE_DIR}/flashinfer"
mkdir -p \
  "${RUNTIME_CACHE_DIR}/xdg" \
  "${RUNTIME_CACHE_DIR}/triton" \
  "${RUNTIME_CACHE_DIR}/torchinductor" \
  "${RUNTIME_CACHE_DIR}/flashinfer"

bind_args=(
  --bind "${HF_CACHE_DIR}:/hf_cache:ro"
  --bind "${HOST_CACHE_DIR}:${CONTAINER_CACHE_DIR}"
  --bind "${RUNTIME_CACHE_DIR}:/runtime_cache"
)
if [[ "${HOST_CACHE_DIR}" != "${CONTAINER_CACHE_DIR}" ]]; then
  # Some clusters symlink $HOME/.cache to a data disk. flashinfer resolves that
  # symlink inside the container, so bind the resolved target as well.
  bind_args+=(--bind "${HOST_CACHE_DIR}:${HOST_CACHE_DIR}")
fi

vllm_args=(
  python3 -m vllm.entrypoints.openai.api_server
  --host "${HOST}"
  --port "${PORT}"
  --model "${MODEL_PATH}"
  --served-model-name "${SERVED_MODEL_NAME}"
  --dtype bfloat16
  --trust-remote-code
  --data-parallel-size "${DATA_PARALLEL_SIZE}"
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
  --max-model-len "${MAX_MODEL_LEN}"
)
if [[ -n "${LIMIT_MM_PER_PROMPT}" ]]; then
  vllm_args+=(--limit-mm-per-prompt "${LIMIT_MM_PER_PROMPT}")
fi
if [[ -n "${MAX_PIXELS}" ]]; then
  vllm_args+=(--mm-processor-kwargs "{\"max_pixels\":${MAX_PIXELS}}")
fi
if [[ "${ENABLE_AUTO_TOOL_CHOICE}" == "1" ]]; then
  vllm_args+=(--enable-auto-tool-choice --tool-call-parser "${TOOL_CALL_PARSER}")
fi

{
  echo "Resolved vLLM Apptainer config:"
  echo "  SIF=${SIF}"
  echo "  HF_CACHE_DIR=${HF_CACHE_DIR}"
  echo "  MODEL_PATH=${MODEL_PATH}"
  echo "  GPU=${GPU}"
  echo "  PORT=${PORT}"
  echo "  RUNTIME_CACHE_DIR=${RUNTIME_CACHE_DIR}"
} >&2

CUDA_VISIBLE_DEVICES="${GPU}" \
APPTAINERENV_CUDA_VISIBLE_DEVICES="${GPU}" \
APPTAINERENV_HF_HOME=/hf_cache \
APPTAINERENV_XDG_CACHE_HOME=/runtime_cache/xdg \
APPTAINERENV_TRITON_CACHE_DIR=/runtime_cache/triton \
APPTAINERENV_TORCHINDUCTOR_CACHE_DIR=/runtime_cache/torchinductor \
APPTAINERENV_FLASHINFER_WORKSPACE_DIR=/runtime_cache/flashinfer \
apptainer exec --nv \
  "${bind_args[@]}" \
  --env "HF_HOME=/hf_cache" \
  --env "XDG_CACHE_HOME=/runtime_cache/xdg" \
  --env "TRITON_CACHE_DIR=/runtime_cache/triton" \
  --env "TORCHINDUCTOR_CACHE_DIR=/runtime_cache/torchinductor" \
  --env "FLASHINFER_WORKSPACE_DIR=/runtime_cache/flashinfer" \
  "${SIF}" \
  "${vllm_args[@]}"
