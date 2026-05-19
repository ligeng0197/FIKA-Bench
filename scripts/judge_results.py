#!/usr/bin/env python3
"""Apply the strict LLM-as-judge prompt to an existing results.jsonl file."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fika_bench.api import preflight_openai_compatible, response_error_message  # noqa: E402
from fika_bench.dataset import DEFAULT_DATASET, read_jsonl, write_json, write_jsonl  # noqa: E402
from fika_bench.judge import run_judge_safe  # noqa: E402
from fika_bench.metrics import write_summary  # noqa: E402
from fika_bench.prompts import JUDGE_SYSTEM_PROMPT  # noqa: E402


def normalize_result(row: dict[str, Any]) -> dict[str, Any]:
    if "parsed_answer" not in row and "prediction" in row:
        row["parsed_answer"] = row.get("prediction", "")
    if "raw_content" not in row and "raw_response" in row:
        row["raw_content"] = row.get("raw_response", "")
    if "ok" not in row:
        row["ok"] = not row.get("error")
    return row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--base-url", default=os.environ.get("JUDGE_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or "")
    parser.add_argument("--api-key", default=os.environ.get("JUDGE_API_KEY") or os.environ.get("OPENAI_API_KEY") or "")
    parser.add_argument("--judge-model", default=os.environ.get("JUDGE_MODEL") or "gpt-5-mini")
    parser.add_argument("--judge-max-tokens", type=int, default=2048)
    parser.add_argument("--token-param", choices=["max_tokens", "max_completion_tokens"], default="max_tokens")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--retries", type=int, default=6)
    parser.add_argument("--retry-base-sleep", type=float, default=8.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-preflight", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.base_url:
        raise SystemExit("Missing judge base URL. Set JUDGE_BASE_URL or pass --base-url.")
    if not args.api_key:
        raise SystemExit("Missing judge API key. Set JUDGE_API_KEY or pass --api-key.")
    args.dataset = args.dataset.resolve()
    args.results = args.results.resolve()
    out_dir = args.out_dir.resolve() if args.out_dir else args.results.parent / "strict_judge"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.no_preflight:
        response = preflight_openai_compatible(
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.judge_model,
            timeout=min(args.timeout, 60),
            token_param=args.token_param,
        )
        if not response.get("ok"):
            raise SystemExit(
                "Judge preflight failed before the long run started: "
                f"status={response.get('status')} error={response_error_message(response)}"
            )

    samples = {row["testset_id"]: row for row in read_jsonl(args.dataset)}
    results = [normalize_result(row) for row in read_jsonl(args.results)]
    judged: list[dict[str, Any]] = []
    for idx, result in enumerate(results, 1):
        testset_id = result.get("testset_id") or result.get("sample_id")
        if testset_id not in samples:
            raise KeyError(f"result row {idx} has unknown testset_id={testset_id!r}")
        result["testset_id"] = testset_id
        row = samples[testset_id]
        result = {**row, **result}
        judged_result = run_judge_safe(
            row=row,
            result=result,
            out_dir=out_dir,
            base_url=args.base_url,
            api_key=args.api_key,
            judge_model=args.judge_model,
            max_tokens=args.judge_max_tokens,
            token_param=args.token_param,
            timeout=args.timeout,
            retries=args.retries,
            retry_base_sleep=args.retry_base_sleep,
            force=args.force,
            resume=args.resume,
        )
        judged.append(judged_result)
        print(json.dumps({"idx": idx, "total": len(results), "testset_id": testset_id, "judge": judged_result.get("judge_verdict", "")}, ensure_ascii=False), flush=True)

    judged.sort(key=lambda item: item.get("testset_id", ""))
    write_jsonl(out_dir / "results.jsonl", judged)
    config: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": "judge_results",
        "dataset": str(args.dataset),
        "source_results": str(args.results),
        "judge_base_url": args.base_url,
        "judge_model": args.judge_model,
        "judge_system_prompt": JUDGE_SYSTEM_PROMPT,
        "api_key": "<not saved>",
    }
    write_json(out_dir / "config.json", config)
    write_summary(out_dir, judged, config)
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    print("SUMMARY_JSON:", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"OUTPUT_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
