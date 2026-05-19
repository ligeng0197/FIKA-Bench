#!/usr/bin/env bash
set -euo pipefail

# Build/download the Apptainer image used by the reproduction scripts from the
# official vLLM OpenAI-compatible Docker image.
#
# Typical use:
#   bash examples/build_vllm_sif.sh
#
# Optional:
#   VLLM_DOCKER_IMAGE: Docker image reference. Defaults to vllm/vllm-openai:latest.
#   OUT: output SIF path. Defaults to ../containers/vllm-openai.sif.
#   FORCE=1: overwrite an existing SIF.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

VLLM_DOCKER_IMAGE="${VLLM_DOCKER_IMAGE:-vllm/vllm-openai:latest}"
OUT="${OUT:-${REPO_ROOT}/../containers/vllm-openai.sif}"
FORCE="${FORCE:-0}"

mkdir -p "$(dirname "${OUT}")"

if [[ -f "${OUT}" && "${FORCE}" != "1" ]]; then
  echo "SIF already exists: ${OUT}" >&2
  echo "Set FORCE=1 to rebuild it, or set OUT=/path/to/new.sif." >&2
  exit 0
fi

echo "Pulling Docker image into Apptainer SIF:"
echo "  docker://${VLLM_DOCKER_IMAGE}"
echo "  -> ${OUT}"

apptainer pull "${OUT}" "docker://${VLLM_DOCKER_IMAGE}"
sha256sum "${OUT}" > "${OUT}.sha256"

echo "Wrote:"
echo "  ${OUT}"
echo "  ${OUT}.sha256"
