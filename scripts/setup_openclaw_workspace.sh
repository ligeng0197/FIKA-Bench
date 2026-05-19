#!/usr/bin/env bash
set -euo pipefail

# Prepare the repository-local OpenClaw workspace used by the benchmark agent
# reproduction. The committed workspace bootstrap files reproduce the context
# injected by the original OpenClaw run, and the two experiment skills are
# committed under workspaces/openclaw/skills. This script validates that layout
# and installs the optional Python dependency needed by reverse-image-search
# when it is not already available.

WORKSPACE="${1:-workspaces/openclaw}"
REVERSE_SKILL_DIR="${WORKSPACE}/skills/reverse-image-search"
REVERSE_VENV="${REVERSE_SKILL_DIR}/scripts/.venv"

for file in AGENTS.md SOUL.md TOOLS.md IDENTITY.md USER.md HEARTBEAT.md MEMORY.md; do
  if [ ! -f "${WORKSPACE}/${file}" ]; then
    echo "Missing OpenClaw bootstrap file: ${WORKSPACE}/${file}" >&2
    exit 1
  fi
done

if [ ! -f "${WORKSPACE}/skills/local-web-search-skill/SKILL.md" ]; then
  echo "Missing local-web-search skill under ${WORKSPACE}/skills/local-web-search-skill" >&2
  exit 1
fi

if [ ! -f "${REVERSE_SKILL_DIR}/SKILL.md" ]; then
  echo "Missing reverse-image-search skill under ${REVERSE_SKILL_DIR}" >&2
  exit 1
fi

if python3 - <<'PY' >/dev/null 2>&1
import PicImageSearch  # noqa: F401
PY
then
  echo "PicImageSearch is already available in the current Python environment."
  exit 0
fi

SEARCH_SCRIPT_DIR="$(cd "${REVERSE_SKILL_DIR}/scripts" && pwd)"
while [ "${SEARCH_SCRIPT_DIR}" != "/" ]; do
  if [ -d "${SEARCH_SCRIPT_DIR}/.deps/PicImageSearch" ]; then
    echo "Using PicImageSearch from ${SEARCH_SCRIPT_DIR}/.deps."
    exit 0
  fi
  SEARCH_SCRIPT_DIR="$(dirname "${SEARCH_SCRIPT_DIR}")"
done

python3 -m venv "${REVERSE_VENV}"
"${REVERSE_VENV}/bin/python" -m pip install -q --upgrade pip
"${REVERSE_VENV}/bin/python" -m pip install -q PicImageSearch "httpx[socks]"
echo "Installed reverse-image-search dependencies into ${REVERSE_VENV}"
