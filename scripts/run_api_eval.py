#!/usr/bin/env python3
"""Run an OpenAI-compatible multimodal API on FIKA-Bench."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fika_bench.api import (  # noqa: E402
    build_vlm_payload,
    call_openai_compatible,
    extract_chat_content,
    image_data_url,
    parse_json_object,
    preflight_openai_compatible,
    response_error_message,
    scrub_image_payload,
)
from fika_bench.dataset import (  # noqa: E402
    DEFAULT_DATASET,
    DEFAULT_IMAGE_ROOT,
    filter_rows,
    read_jsonl,
    resolve_image_path,
    safe_name,
    sha256_file,
    utc_stamp,
    write_json,
    write_jsonl,
)
from fika_bench.judge import run_judge_safe  # noqa: E402
from fika_bench.metrics import normalize_answer, write_summary  # noqa: E402
from fika_bench.prompts import JUDGE_SYSTEM_PROMPT, SYSTEM_PROMPT  # noqa: E402


def make_output_dir(model: str, dataset: Path) -> Path:
    return ROOT / "results" / f"api_{safe_name(model)}_{dataset.parent.name}_{utc_stamp()}"


def make_sample_error_result(row: dict[str, Any], args: argparse.Namespace, out_dir: Path, exc: BaseException) -> dict[str, Any]:
    testset_id = row.get("testset_id", "unknown")
    expected = str(row.get("answer", "")).strip()
    error_type = type(exc).__name__
    error = str(exc)
    result = {
        "testset_id": testset_id,
        "record_id": row.get("record_id", ""),
        "sample_id": row.get("sample_id", ""),
        "source_domain": row.get("source_domain", ""),
        "source_group": row.get("source_group", ""),
        "big_category_en": row.get("big_category_en", ""),
        "big_category_zh": row.get("big_category_zh", ""),
        "mid_category_en": row.get("mid_category_en", ""),
        "mid_category_zh": row.get("mid_category_zh", ""),
        "question": row.get("question", ""),
        "expected_answer": expected,
        "model_requested": args.model,
        "model_returned": "",
        "ok": False,
        "status": "error",
        "elapsed_sec": 0,
        "raw_content": "",
        "parsed_answer": "",
        "parsed_confidence": None,
        "parsed_rationale": "",
        "parse_error": f"exception: {error_type}: {error}",
        "error_type": error_type,
        "error": error,
        "exact_match_norm": False,
        "contains_match_norm": False,
        "image_relpath": row.get("image_relpath", ""),
        "raw_input_path": f"raw_inputs/{testset_id}.json",
        "raw_output_path": f"raw_outputs/{testset_id}.json",
    }
    write_json(
        out_dir / "raw_outputs" / f"{testset_id}.json",
        {"ok": False, "status": "error", "error_type": error_type, "error": error},
    )
    write_json(out_dir / "per_sample_results" / f"{testset_id}.json", result)
    return result


def evaluate_one(row: dict[str, Any], args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    testset_id = row["testset_id"]
    raw_output_path = out_dir / "raw_outputs" / f"{testset_id}.json"
    result_path = out_dir / "per_sample_results" / f"{testset_id}.json"

    result: dict[str, Any] | None = None
    force_judge = False
    if args.resume and raw_output_path.exists() and result_path.exists():
        result = json.loads(result_path.read_text(encoding="utf-8"))
        complete = bool(result.get("ok") and not result.get("parse_error") and result.get("parsed_answer"))
        if args.rerun_failed and not complete:
            result = None

    if result is None:
        force_judge = True
        image_path = resolve_image_path(row, args.image_root)
        data_url, encoded_meta = image_data_url(
            image_path,
            max_long_side=args.api_image_max_long_side,
            jpeg_quality=args.api_image_jpeg_quality,
        )
        payload = build_vlm_payload(row, data_url, args.model, args.max_tokens, args.token_param)
        image_meta = {"relpath": row["image_relpath"], "path": str(image_path), **encoded_meta}
        write_json(
            out_dir / "raw_inputs" / f"{testset_id}.json",
            {
                "testset_id": testset_id,
                "record_id": row.get("record_id", ""),
                "sample_id": row.get("sample_id", ""),
                "source_domain": row.get("source_domain", ""),
                "source_group": row.get("source_group", ""),
                "question": row.get("question", ""),
                "question_original": row.get("question_original", ""),
                "image": image_meta,
                "endpoint": args.base_url.rstrip("/") + "/chat/completions",
                "request_payload_without_image_base64": scrub_image_payload(payload, image_meta),
            },
        )
        response = call_openai_compatible(
            args.base_url,
            args.api_key,
            payload,
            args.timeout,
            args.retries,
            args.retry_base_sleep,
        )
        write_json(raw_output_path, response)

        body = response.get("body") or {}
        content = extract_chat_content(body)
        parsed, parse_error = parse_json_object(content)
        predicted = ""
        confidence = None
        rationale = ""
        if parsed:
            predicted = str(parsed.get("answer", "")).strip()
            confidence = parsed.get("confidence")
            rationale = str(parsed.get("rationale", "")).strip()
        expected = str(row.get("answer", "")).strip()
        predicted_norm = normalize_answer(predicted)
        expected_norm = normalize_answer(expected)
        result = {
            "testset_id": testset_id,
            "record_id": row.get("record_id", ""),
            "sample_id": row.get("sample_id", ""),
            "source_domain": row.get("source_domain", ""),
            "source_group": row.get("source_group", ""),
            "big_category_en": row.get("big_category_en", ""),
            "big_category_zh": row.get("big_category_zh", ""),
            "mid_category_en": row.get("mid_category_en", ""),
            "mid_category_zh": row.get("mid_category_zh", ""),
            "question": row.get("question", ""),
            "expected_answer": expected,
            "model_requested": args.model,
            "model_returned": body.get("model", "") if isinstance(body, dict) else "",
            "ok": response.get("ok", False),
            "status": response.get("status"),
            "elapsed_sec": response.get("elapsed_sec"),
            "raw_content": content,
            "parsed_answer": predicted,
            "parsed_confidence": confidence,
            "parsed_rationale": rationale,
            "parse_error": parse_error,
            "exact_match_norm": bool(predicted_norm and predicted_norm == expected_norm),
            "contains_match_norm": bool(
                predicted_norm
                and expected_norm
                and (predicted_norm in expected_norm or expected_norm in predicted_norm)
            ),
            "image_relpath": row.get("image_relpath", ""),
            "raw_input_path": f"raw_inputs/{testset_id}.json",
            "raw_output_path": f"raw_outputs/{testset_id}.json",
        }
        write_json(result_path, result)

    if args.judge:
        result = run_judge_safe(
            row=row,
            result=result,
            out_dir=out_dir,
            base_url=args.judge_base_url,
            api_key=args.judge_api_key,
            judge_model=args.judge_model,
            max_tokens=args.judge_max_tokens,
            token_param=args.judge_token_param,
            timeout=args.judge_timeout,
            retries=args.judge_retries,
            retry_base_sleep=args.judge_retry_base_sleep,
            force=force_judge,
            resume=args.resume,
        )
    return result


def evaluate_one_safe(row: dict[str, Any], args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    try:
        return evaluate_one(row, args, out_dir)
    except Exception as exc:  # noqa: BLE001
        return make_sample_error_result(row, args, out_dir, exc)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT)
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL") or os.environ.get("API_BASE_URL") or "")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY") or os.environ.get("API_KEY") or "")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--source-domain", choices=["", "open", "real_life"], default="")
    parser.add_argument("--big-category", default="")
    parser.add_argument("--mid-category", default="")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--retry-base-sleep", type=float, default=5.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--token-param", choices=["max_tokens", "max_completion_tokens"], default="max_tokens")
    parser.add_argument("--api-image-max-long-side", type=int, default=0)
    parser.add_argument("--api-image-jpeg-quality", type=int, default=90)
    parser.add_argument("--judge", action="store_true")
    parser.add_argument("--judge-base-url", default=os.environ.get("JUDGE_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or "")
    parser.add_argument("--judge-api-key", default=os.environ.get("JUDGE_API_KEY") or os.environ.get("OPENAI_API_KEY") or "")
    parser.add_argument("--judge-model", default=os.environ.get("JUDGE_MODEL") or "")
    parser.add_argument("--judge-max-tokens", type=int, default=512)
    parser.add_argument("--judge-token-param", choices=["max_tokens", "max_completion_tokens"], default="max_tokens")
    parser.add_argument("--judge-timeout", type=int, default=180)
    parser.add_argument("--judge-retries", type=int, default=6)
    parser.add_argument("--judge-retry-base-sleep", type=float, default=8.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--rerun-failed", action="store_true")
    parser.add_argument("--no-preflight", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.base_url:
        raise SystemExit("Missing base URL. Set OPENAI_BASE_URL or pass --base-url.")
    if not args.api_key:
        raise SystemExit("Missing API key. Set OPENAI_API_KEY or pass --api-key.")
    if args.judge:
        if not args.judge_base_url:
            args.judge_base_url = args.base_url
        if not args.judge_api_key:
            args.judge_api_key = args.api_key
        if not args.judge_model:
            args.judge_model = args.model
        if not args.judge_base_url or not args.judge_api_key:
            raise SystemExit("Missing judge API settings. Set JUDGE_BASE_URL/JUDGE_API_KEY or pass them explicitly.")

    args.dataset = args.dataset.resolve()
    args.image_root = args.image_root.resolve()
    rows = filter_rows(
        read_jsonl(args.dataset),
        source_domain=args.source_domain,
        big_category=args.big_category,
        mid_category=args.mid_category,
        offset=args.offset,
        limit=args.limit,
    )
    if not rows:
        raise SystemExit("No rows to evaluate.")

    out_dir = args.out_dir.resolve() if args.out_dir else make_output_dir(args.model, args.dataset)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": "run_api_eval",
        "base_url": args.base_url,
        "model": args.model,
        "dataset": str(args.dataset),
        "dataset_sha256": sha256_file(args.dataset),
        "image_root": str(args.image_root),
        "rows": len(rows),
        "offset": args.offset,
        "limit": args.limit,
        "source_domain": args.source_domain,
        "big_category": args.big_category,
        "mid_category": args.mid_category,
        "concurrency": args.concurrency,
        "timeout": args.timeout,
        "retries": args.retries,
        "max_tokens": args.max_tokens,
        "token_param": args.token_param,
        "api_image_max_long_side": args.api_image_max_long_side,
        "judge": args.judge,
        "judge_base_url": args.judge_base_url if args.judge else "",
        "judge_model": args.judge_model if args.judge else "",
        "system_prompt": SYSTEM_PROMPT,
        "judge_system_prompt": JUDGE_SYSTEM_PROMPT if args.judge else "",
        "api_key": "<not saved>",
        "judge_api_key": "<not saved>" if args.judge else "",
    }
    write_json(out_dir / "config.json", config)
    (out_dir / "prompt.txt").write_text(SYSTEM_PROMPT, encoding="utf-8")

    if not args.no_preflight:
        response = preflight_openai_compatible(
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model,
            timeout=min(args.timeout, 60),
            token_param=args.token_param,
        )
        if not response.get("ok"):
            raise SystemExit(
                "Model API preflight failed before the long run started: "
                f"status={response.get('status')} error={response_error_message(response)}"
            )
        if args.judge:
            judge_response = preflight_openai_compatible(
                base_url=args.judge_base_url,
                api_key=args.judge_api_key,
                model=args.judge_model,
                timeout=min(args.judge_timeout, 60),
                token_param=args.judge_token_param,
            )
            if not judge_response.get("ok"):
                raise SystemExit(
                    "Judge API preflight failed before the long run started: "
                    f"status={judge_response.get('status')} error={response_error_message(judge_response)}"
                )

    results: list[dict[str, Any]] = []
    if args.concurrency <= 1:
        for idx, row in enumerate(rows, 1):
            result = evaluate_one_safe(row, args, out_dir)
            results.append(result)
            print(json.dumps({"idx": idx, "total": len(rows), "testset_id": row["testset_id"], "answer": result.get("parsed_answer", ""), "judge": result.get("judge_verdict", "")}, ensure_ascii=False), flush=True)
            write_jsonl(out_dir / "results.jsonl", sorted(results, key=lambda item: item.get("testset_id", "")))
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            future_to_row = {executor.submit(evaluate_one_safe, row, args, out_dir): row for row in rows}
            for idx, future in enumerate(concurrent.futures.as_completed(future_to_row), 1):
                row = future_to_row[future]
                result = future.result()
                results.append(result)
                print(json.dumps({"idx": idx, "total": len(rows), "testset_id": row["testset_id"], "answer": result.get("parsed_answer", ""), "judge": result.get("judge_verdict", "")}, ensure_ascii=False), flush=True)
                write_jsonl(out_dir / "results.jsonl", sorted(results, key=lambda item: item.get("testset_id", "")))

    results.sort(key=lambda item: item.get("testset_id", ""))
    write_jsonl(out_dir / "results.jsonl", results)
    write_summary(out_dir, results, config)
    print(f"OUTPUT_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
