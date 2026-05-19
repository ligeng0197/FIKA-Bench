---
name: reverse-image-search
description: "Reverse image search (find image source, visually similar images). Use when user provides an image and wants to find its origin, similar images, or verify authenticity. Uses API-key-free PicImageSearch engines that are prevalidated for this workspace: Baidu first, TinEye second."
---

# Reverse Image Search

Find the source, similar images, or provenance for an image using API-key-free reverse image search.

## Setup

In this experiment workspace, the script first tries a sibling `.venv` and then falls back to the repo-local `.deps` directory that already contains `PicImageSearch`.

If you use this skill outside the experiment workspace and imports fail, create a local venv:

```bash
SKILL_DIR="$(dirname "$0")/.."
python3 -m venv "$SKILL_DIR/scripts/.venv"
"$SKILL_DIR/scripts/.venv/bin/pip" install -q PicImageSearch "httpx[socks]"
```

## Usage

```bash
python3 {baseDir}/scripts/search.py "<image_url_or_path>" [baidu|tineye|all] [limit]
```

- **image_url_or_path**: HTTP(S) URL or local file path
- **engine**: `baidu` (default), `tineye`, or `all`
- **limit**: Max results per engine (default: 10)

Output is JSON with matched results including URL, thumbnail, title/domain, and source engine.

## Engine Selection

- **baidu** — Best current structured output in this environment; good first pass
- **tineye** — Useful secondary exact/near-duplicate source
- **all** — Query both engines in sequence

## Typical Workflow

1. User provides image (URL or local file path)
2. Run `baidu` first
3. If you need more provenance or duplicate confirmation, retry with `tineye` or `all`
4. Summarize source pages, duplicates, and repeated domains
