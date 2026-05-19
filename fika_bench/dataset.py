from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = REPO_ROOT / "data" / "manifest.jsonl"
DEFAULT_IMAGE_ROOT = REPO_ROOT / "data"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_name(value: str) -> str:
    value = value.strip() or "unnamed"
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def resolve_image_path(row: dict[str, Any], image_root: Path) -> Path:
    image_relpath = row.get("image_relpath")
    if not image_relpath:
        raise KeyError(f"row {row.get('testset_id', '<unknown>')} has no image_relpath")
    return image_root / image_relpath


def filter_rows(
    rows: list[dict[str, Any]],
    *,
    source_domain: str = "",
    big_category: str = "",
    mid_category: str = "",
    offset: int = 0,
    limit: int = 0,
) -> list[dict[str, Any]]:
    selected = rows
    if source_domain:
        selected = [row for row in selected if str(row.get("source_domain", "")).lower() == source_domain.lower()]
    if big_category:
        selected = [
            row
            for row in selected
            if big_category.lower()
            in {str(row.get("big_category_en", "")).lower(), str(row.get("big_category_id", "")).lower()}
        ]
    if mid_category:
        selected = [
            row
            for row in selected
            if mid_category.lower()
            in {str(row.get("mid_category_en", "")).lower(), str(row.get("mid_category_id", "")).lower()}
        ]
    if offset:
        selected = selected[offset:]
    if limit:
        selected = selected[:limit]
    return selected
