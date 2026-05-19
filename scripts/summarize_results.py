#!/usr/bin/env python3
"""Summarize a FIKA-Bench results.jsonl file by source and category."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fika_bench.dataset import read_jsonl  # noqa: E402
from fika_bench.metrics import write_summary  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.results)
    out_dir = args.out_dir.resolve() if args.out_dir else args.results.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    write_summary(out_dir, rows, {"source_results": str(args.results.resolve())})
    print(f"SUMMARY={out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
