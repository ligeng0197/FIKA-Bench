#!/usr/bin/env python3
"""Run OpenCode on FIKA-Bench and preserve raw event streams."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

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
from fika_bench.metrics import normalize_answer, write_summary  # noqa: E402
from fika_bench.prompts import build_agent_prompt  # noqa: E402


def make_output_dir(model: str, dataset: Path) -> Path:
    return ROOT / "results" / f"opencode_{safe_name(model)}_{dataset.parent.name}_{utc_stamp()}"


def make_sample_error_result(row: dict[str, Any], args: argparse.Namespace, out_dir: Path, exc: BaseException) -> dict[str, Any]:
    testset_id = row.get("testset_id", "unknown")
    expected = str(row.get("answer", "")).strip()
    error_type = type(exc).__name__
    error = str(exc)
    result = {
        "sample_id": testset_id,
        "testset_id": testset_id,
        "record_id": row.get("record_id", ""),
        "source_domain": row.get("source_domain", ""),
        "source_group": row.get("source_group", ""),
        "big_category_en": row.get("big_category_en", ""),
        "big_category_zh": row.get("big_category_zh", ""),
        "mid_category_en": row.get("mid_category_en", ""),
        "mid_category_zh": row.get("mid_category_zh", ""),
        "expected_answer": expected,
        "question": row.get("question", ""),
        "prompt": "",
        "prediction": "",
        "parsed_answer": "",
        "ok": False,
        "status": "error",
        "raw_content": "",
        "raw_response": json.dumps([{"text": "", "error": error}], ensure_ascii=False),
        "exact_match_norm": False,
        "contains_match_norm": False,
        "elapsed_sec": 0,
        "latency_sec": 0,
        "model_requested": f"opencode/{args.model}",
        "model_returned": args.model,
        "error": error,
        "error_type": error_type,
        "condition": args.condition,
        "tool_events": 0,
        "tool_steps": 0,
        "attempt": 0,
        "attempts": 0,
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


def stable_image_name(testset_id: str, source_path: Path) -> str:
    digest = hashlib.sha1(f"{testset_id}:{source_path}".encode("utf-8")).hexdigest()[:16]
    suffix = source_path.suffix or ".jpg"
    return f"img_{digest}{suffix.lower()}"


def stage_image(row: dict[str, Any], image_root: Path, workspace: Path) -> tuple[Path, str, Path]:
    source = resolve_image_path(row, image_root)
    staged_dir = workspace / "_inputs"
    staged_dir.mkdir(parents=True, exist_ok=True)
    staged = staged_dir / stable_image_name(row["testset_id"], source)
    if not staged.exists() or staged.stat().st_size != source.stat().st_size:
        shutil.copy2(source, staged)
    return source, str(staged.relative_to(workspace)), staged


def parse_events(stdout: str) -> tuple[list[dict[str, Any]], list[str]]:
    events: list[dict[str, Any]] = []
    errors: list[str] = []
    for idx, line in enumerate(stdout.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"line {idx}: {exc}: {line[:300]}")
            continue
        if isinstance(value, dict):
            events.append(value)
        else:
            errors.append(f"line {idx}: json_not_object")
    return events, errors


def clean_prediction_text(text: str) -> str:
    value = text.strip()
    while value.lower().startswith("<think>"):
        end = value.lower().find("</think>")
        if end < 0:
            break
        value = value[end + len("</think>") :].strip()
    return value


def extract_prediction(events: list[dict[str, Any]]) -> str:
    texts: list[str] = []
    for event in events:
        if event.get("type") != "text":
            continue
        part = event.get("part") or {}
        text = part.get("text")
        if isinstance(text, str) and text.strip():
            texts.append(text.strip())
    return clean_prediction_text(texts[-1]) if texts else ""


def event_counts(events: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for event in events:
        key = str(event.get("type") or "unknown")
        counts[key] = counts.get(key, 0) + 1
    return counts


def evaluate_one(row: dict[str, Any], args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    testset_id = row["testset_id"]
    result_path = out_dir / "per_sample_results" / f"{testset_id}.json"
    raw_output_path = out_dir / "raw_outputs" / f"{testset_id}.json"
    if args.resume and result_path.exists() and raw_output_path.exists():
        result = json.loads(result_path.read_text(encoding="utf-8"))
        complete = bool(result.get("ok") and (result.get("parsed_answer") or result.get("prediction")))
        if complete or not args.rerun_failed:
            return result

    source_image, staged_tool_path, staged_image = stage_image(row, args.image_root, args.workspace)
    prompt = build_agent_prompt(row, staged_tool_path, args.image_tool_name)
    command = [
        str(args.opencode_bin),
        "run",
        "--format",
        "json",
        "--model",
        args.model,
    ]
    if args.show_thinking:
        command.append("--thinking")
    if not args.no_file_attachment:
        command.extend(["--file", staged_tool_path])
    command.extend(["--title", f"FIKA-Bench {testset_id}", prompt])

    env = os.environ.copy()
    env["OPENCODE_CONFIG"] = str(args.config)
    env.setdefault("NO_COLOR", "1")
    if args.enable_exa:
        env["OPENCODE_ENABLE_EXA"] = "1"

    image_meta = {
        "relpath": row["image_relpath"],
        "path": str(source_image),
        "sha256": sha256_file(source_image),
        "bytes": source_image.stat().st_size,
        "staged_tool_path": staged_tool_path,
        "staged_path": str(staged_image),
        "staged_sha256": sha256_file(staged_image),
    }
    write_json(
        out_dir / "raw_inputs" / f"{testset_id}.json",
        {
            "testset_id": testset_id,
            "record_id": row.get("record_id", ""),
            "sample_id": row.get("sample_id", ""),
            "source_domain": row.get("source_domain", ""),
            "source_group": row.get("source_group", ""),
            "question": row.get("question", ""),
            "image": image_meta,
            "prompt": prompt,
            "opencode_command": command,
            "opencode_cwd": str(args.workspace),
            "model_requested": args.model,
            "config_path": str(args.config),
            "image_tool_name": args.image_tool_name,
            "no_file_attachment": args.no_file_attachment,
            "show_thinking": args.show_thinking,
        },
    )

    attempts: list[dict[str, Any]] = []
    total_started = time.time()
    stdout = ""
    stderr = ""
    returncode: int | None = None
    timed_out = False
    error = ""
    error_type = ""
    events: list[dict[str, Any]] = []
    parse_errors: list[str] = []
    prediction = ""
    counts: dict[str, int] = {}
    for attempt in range(args.retries + 1):
        started = time.time()
        try:
            proc = subprocess.run(
                command,
                cwd=args.workspace,
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=args.timeout_sec,
                check=False,
            )
            stdout = proc.stdout
            stderr = proc.stderr
            returncode = proc.returncode
            timed_out = False
            error = "" if proc.returncode == 0 else f"opencode exited with code {proc.returncode}"
            error_type = "" if proc.returncode == 0 else "OpenCodeExitError"
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout or b"").decode("utf-8", "replace")
            stderr = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr or b"").decode("utf-8", "replace")
            returncode = None
            timed_out = True
            error = f"opencode timed out after {args.timeout_sec}s"
            error_type = "TimeoutExpired"
        except Exception as exc:  # noqa: BLE001
            stdout = ""
            stderr = ""
            returncode = None
            timed_out = False
            error = str(exc)
            error_type = type(exc).__name__

        elapsed = round(time.time() - started, 3)
        events, parse_errors = parse_events(stdout)
        prediction = extract_prediction(events)
        counts = event_counts(events)
        if returncode == 0 and not timed_out and not error and not prediction:
            error = "no text event prediction extracted"
            error_type = "EmptyPrediction"
        attempts.append(
            {
                "attempt": attempt,
                "ok": bool(returncode == 0 and not timed_out and not error),
                "elapsed_sec": elapsed,
                "returncode": returncode,
                "timed_out": timed_out,
                "stdout": stdout,
                "stderr": stderr,
                "events": events,
                "event_parse_errors": parse_errors,
                "event_counts": counts,
                "raw_content": prediction,
                "error_type": error_type,
                "error": error,
            }
        )
        retry_blob = f"{error}\n{stderr}".lower()
        retryable = (
            attempt < args.retries
            and (error_type == "EmptyPrediction" or "rate limit" in retry_blob or "too many requests" in retry_blob or "429" in retry_blob)
        )
        if not retryable:
            break
        time.sleep(args.retry_base_sleep * (attempt + 1))

    total_elapsed = round(time.time() - total_started, 3)
    ok = bool(returncode == 0 and not timed_out and not error)
    write_json(
        raw_output_path,
        {
            "ok": ok,
            "status": "generated" if ok else "error",
            "total_elapsed_sec": total_elapsed,
            "attempt": len(attempts) - 1,
            "attempts": attempts,
            "returncode": returncode,
            "timed_out": timed_out,
            "stdout": stdout,
            "stderr": stderr,
            "events": events,
            "event_parse_errors": parse_errors,
            "event_counts": counts,
            "raw_content": prediction,
            "error_type": error_type,
            "error": error,
        },
    )

    expected = str(row.get("answer", "")).strip()
    predicted_norm = normalize_answer(prediction)
    expected_norm = normalize_answer(expected)
    result = {
        "sample_id": testset_id,
        "testset_id": testset_id,
        "record_id": row.get("record_id", ""),
        "source_domain": row.get("source_domain", ""),
        "source_group": row.get("source_group", ""),
        "big_category_en": row.get("big_category_en", ""),
        "big_category_zh": row.get("big_category_zh", ""),
        "mid_category_en": row.get("mid_category_en", ""),
        "mid_category_zh": row.get("mid_category_zh", ""),
        "expected_answer": expected,
        "question": row.get("question", ""),
        "prompt": prompt,
        "prediction": prediction,
        "parsed_answer": prediction,
        "ok": ok,
        "status": "generated" if ok else "error",
        "raw_content": prediction,
        "raw_response": json.dumps([{"text": prediction, "event_counts": counts}], ensure_ascii=False),
        "exact_match_norm": bool(predicted_norm and predicted_norm == expected_norm),
        "contains_match_norm": bool(
            predicted_norm and expected_norm and (predicted_norm in expected_norm or expected_norm in predicted_norm)
        ),
        "elapsed_sec": total_elapsed,
        "latency_sec": total_elapsed,
        "model_requested": f"opencode/{args.model}",
        "model_returned": args.model,
        "error": error or None,
        "error_type": error_type,
        "condition": args.condition,
        "tool_events": counts.get("tool_use", 0),
        "tool_steps": len([event for event in events if event.get("type") == "tool_use"]),
        "attempt": len(attempts) - 1,
        "attempts": len(attempts),
        "image_relpath": row.get("image_relpath", ""),
        "raw_input_path": f"raw_inputs/{testset_id}.json",
        "raw_output_path": f"raw_outputs/{testset_id}.json",
    }
    write_json(result_path, result)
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
    parser.add_argument("--workspace", type=Path, default=ROOT / "workspaces" / "opencode")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "opencode.example.json")
    parser.add_argument("--opencode-bin", type=Path, default=Path("opencode"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--condition", default="opencode")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--source-domain", choices=["", "open", "real_life"], default="")
    parser.add_argument("--big-category", default="")
    parser.add_argument("--mid-category", default="")
    parser.add_argument("--timeout-sec", type=int, default=300)
    parser.add_argument("--image-tool-name", default="")
    parser.add_argument("--no-file-attachment", action="store_true")
    parser.add_argument("--show-thinking", action="store_true")
    parser.add_argument("--enable-exa", action="store_true")
    parser.add_argument("--retries", type=int, default=0)
    parser.add_argument("--retry-base-sleep", type=float, default=5.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--rerun-failed", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.dataset = args.dataset.resolve()
    args.image_root = args.image_root.resolve()
    args.workspace = args.workspace.resolve()
    args.config = args.config.resolve()
    args.workspace.mkdir(parents=True, exist_ok=True)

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
        "runner": "run_opencode_eval",
        "dataset": str(args.dataset),
        "dataset_sha256": sha256_file(args.dataset),
        "image_root": str(args.image_root),
        "workspace": str(args.workspace),
        "opencode_config": str(args.config),
        "opencode_bin": str(args.opencode_bin),
        "model": args.model,
        "condition": args.condition,
        "rows": len(rows),
        "timeout_sec": args.timeout_sec,
    }
    write_json(out_dir / "config.json", config)

    results: list[dict[str, Any]] = []
    for idx, row in enumerate(rows, 1):
        result = evaluate_one_safe(row, args, out_dir)
        results.append(result)
        print(
            json.dumps(
                {
                    "idx": idx,
                    "total": len(rows),
                    "testset_id": result["testset_id"],
                    "ok": result.get("ok"),
                    "prediction": str(result.get("prediction", ""))[:120],
                    "error": result.get("error"),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        write_jsonl(out_dir / "results.jsonl", sorted(results, key=lambda item: item.get("testset_id", "")))

    results.sort(key=lambda item: item.get("testset_id", ""))
    write_jsonl(out_dir / "results.jsonl", results)
    write_summary(out_dir, results, config)
    print(f"OUTPUT_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    main()
