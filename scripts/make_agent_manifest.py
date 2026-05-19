#!/usr/bin/env python3
"""Create an agent-friendly manifest for OpenClaw/OpenCode runs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fika_bench.dataset import DEFAULT_DATASET, DEFAULT_IMAGE_ROOT, filter_rows, read_jsonl, resolve_image_path, write_jsonl  # noqa: E402


def convert(row: dict[str, Any], image_root: Path, *, absolute_image_paths: bool = False) -> dict[str, Any]:
    image_path = resolve_image_path(row, image_root).resolve()
    if absolute_image_paths:
        image_path_value = str(image_path)
    else:
        image_path_value = str(image_path.relative_to(ROOT))
    return {
        "testset_id": row["testset_id"],
        "sample_id": row["testset_id"],
        "record_id": row.get("record_id", ""),
        "source_id": row.get("sample_id", ""),
        "source_domain": row.get("source_domain", ""),
        "source_group": row.get("source_group", ""),
        "dataset": row.get("big_category_en", ""),
        "class_id": row.get("mid_category_id", ""),
        "class_name": row.get("answer", ""),
        "ground_truth": row.get("answer", ""),
        "answer": row.get("answer", ""),
        "question": row.get("question", ""),
        "big_category_en": row.get("big_category_en", ""),
        "big_category_zh": row.get("big_category_zh", ""),
        "mid_category_en": row.get("mid_category_en", ""),
        "mid_category_zh": row.get("mid_category_zh", ""),
        "image_relpath": row.get("image_relpath", ""),
        "image_path": image_path_value,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "agent_manifest.jsonl")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--source-domain", choices=["", "open", "real_life"], default="")
    parser.add_argument("--big-category", default="")
    parser.add_argument("--mid-category", default="")
    parser.add_argument("--absolute-image-paths", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = filter_rows(
        read_jsonl(args.dataset),
        source_domain=args.source_domain,
        big_category=args.big_category,
        mid_category=args.mid_category,
        offset=args.offset,
        limit=args.limit,
    )
    write_jsonl(args.out, [convert(row, args.image_root, absolute_image_paths=args.absolute_image_paths) for row in rows])
    print(f"WROTE={args.out}")
    print(f"ROWS={len(rows)}")


if __name__ == "__main__":
    main()
