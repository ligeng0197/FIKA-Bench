#!/usr/bin/env python3
"""Run a local HuggingFace/Qwen-style vision-language model on FIKA-Bench."""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fika_bench.api import parse_json_object, preflight_openai_compatible, response_error_message  # noqa: E402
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
from fika_bench.prompts import JUDGE_SYSTEM_PROMPT, SYSTEM_PROMPT, build_model_user_text  # noqa: E402


def make_output_dir(model: str, dataset: Path) -> Path:
    return ROOT / "results" / f"local_{safe_name(model)}_{dataset.parent.name}_{utc_stamp()}"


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


def image_meta(path: Path, relpath: str) -> dict[str, Any]:
    return {
        "relpath": relpath,
        "path": str(path),
        "mime": mimetypes.guess_type(str(path))[0] or "image/jpeg",
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
    }


def model_class_for_checkpoint(model_path: Path):
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    model_type = str(getattr(config, "model_type", "") or "")
    candidates: list[tuple[set[str], str]] = [
        ({"qwen3_vl", "qwen3_vl_moe"}, "Qwen3VLForConditionalGeneration"),
        ({"qwen3_5_vl", "qwen3_5_vl_moe", "qwen3_5"}, "Qwen3_5ForConditionalGeneration"),
        ({"qwen2_5_vl"}, "Qwen2_5_VLForConditionalGeneration"),
        ({"qwen2_vl"}, "Qwen2VLForConditionalGeneration"),
    ]
    import transformers

    for names, class_name in candidates:
        if model_type in names and hasattr(transformers, class_name):
            return getattr(transformers, class_name), model_type
    if hasattr(transformers, "AutoModelForImageTextToText"):
        return transformers.AutoModelForImageTextToText, model_type
    if hasattr(transformers, "AutoModelForVision2Seq"):
        return transformers.AutoModelForVision2Seq, model_type
    raise RuntimeError(f"No supported model class found for model_type={model_type!r}.")


def build_messages(row: dict[str, Any], image_path: Path, max_pixels: int = 0) -> list[dict[str, Any]]:
    image_item: dict[str, Any] = {"type": "image", "image": str(image_path)}
    if max_pixels > 0:
        image_item["max_pixels"] = max_pixels
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                image_item,
                {"type": "text", "text": build_model_user_text(row)},
            ],
        },
    ]


def parse_model_json_lenient(content: str) -> tuple[dict[str, Any] | None, str]:
    parsed, parse_error = parse_json_object(content)
    if parsed:
        return parsed, parse_error
    text = (content or "").strip()
    decoder = json.JSONDecoder()
    for idx, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[idx:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value, ""
    return None, parse_error


def make_first_json_stopper(processor: Any, input_len: int):
    from transformers import StoppingCriteria

    class FirstJsonObjectStoppingCriteria(StoppingCriteria):
        def __init__(self, min_new_tokens: int = 8) -> None:
            self.min_new_tokens = min_new_tokens

        def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
            generated_ids = input_ids[0, input_len:]
            if generated_ids.numel() < self.min_new_tokens:
                return False
            text = processor.decode(
                generated_ids.detach().cpu(),
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            parsed, _ = parse_model_json_lenient(text)
            return parsed is not None

    return FirstJsonObjectStoppingCriteria()


def prepare_inputs(processor: Any, messages: list[dict[str, Any]], disable_thinking: bool = False) -> tuple[dict[str, Any], str]:
    try:
        from qwen_vl_utils import process_vision_info
    except ImportError as exc:
        raise RuntimeError("qwen-vl-utils is required for the local Transformers runner.") from exc

    chat_template_kwargs: dict[str, Any] = {}
    if disable_thinking:
        chat_template_kwargs["enable_thinking"] = False
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        **chat_template_kwargs,
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    return inputs, text


def evaluate_one(
    row: dict[str, Any],
    args: argparse.Namespace,
    out_dir: Path,
    model: Any,
    processor: Any,
) -> dict[str, Any]:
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
        meta = image_meta(image_path, row["image_relpath"])
        messages = build_messages(row, image_path, args.max_pixels)
        messages_for_disk = json.loads(json.dumps(messages, ensure_ascii=False))
        for message in messages_for_disk:
            if isinstance(message.get("content"), list):
                for item in message["content"]:
                    if item.get("type") == "image":
                        item["image"] = f"<image path omitted; sha256={meta['sha256']}; relpath={meta['relpath']}>"
        raw_input = {
            "testset_id": testset_id,
            "record_id": row.get("record_id", ""),
            "sample_id": row.get("sample_id", ""),
            "source_domain": row.get("source_domain", ""),
            "source_group": row.get("source_group", ""),
            "question": row.get("question", ""),
            "image": meta,
            "local_model_path": str(args.model_path),
            "model_requested": args.model,
            "max_pixels": args.max_pixels,
            "disable_thinking": args.disable_thinking,
            "messages_without_image_bytes": messages_for_disk,
        }

        started = time.time()
        content = ""
        ok = False
        error = ""
        error_type = ""
        try:
            inputs, chat_template_text = prepare_inputs(processor, messages, args.disable_thinking)
            raw_input["chat_template_text"] = chat_template_text
            write_json(out_dir / "raw_inputs" / f"{testset_id}.json", raw_input)
            inputs = {key: value.to(model.device) for key, value in inputs.items()}
            input_len = inputs["input_ids"].shape[-1]
            generation_kwargs: dict[str, Any] = {
                "max_new_tokens": args.max_new_tokens,
                "do_sample": False,
            }
            if args.stop_after_first_json:
                from transformers import StoppingCriteriaList

                generation_kwargs["stopping_criteria"] = StoppingCriteriaList(
                    [make_first_json_stopper(processor, input_len)]
                )
            with torch.inference_mode():
                generated = model.generate(**inputs, **generation_kwargs)
            generated_trimmed = generated[:, input_len:]
            content = processor.batch_decode(
                generated_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0].strip()
            ok = True
        except Exception as exc:  # noqa: BLE001
            error_type = type(exc).__name__
            error = str(exc)
            raw_input.setdefault("chat_template_text", "")
            write_json(out_dir / "raw_inputs" / f"{testset_id}.json", raw_input)
        elapsed = round(time.time() - started, 3)
        write_json(
            raw_output_path,
            {
                "ok": ok,
                "status": "generated" if ok else "error",
                "elapsed_sec": elapsed,
                "raw_content": content,
                "error_type": error_type,
                "error": error,
            },
        )
        parsed, parse_error = parse_json_object(content)
        predicted = str(parsed.get("answer", "")).strip() if parsed else ""
        confidence = parsed.get("confidence") if parsed else None
        rationale = str(parsed.get("rationale", "")).strip() if parsed else ""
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
            "model_returned": "",
            "ok": ok,
            "status": "generated" if ok else "error",
            "elapsed_sec": elapsed,
            "raw_content": content,
            "parsed_answer": predicted,
            "parsed_confidence": confidence,
            "parsed_rationale": rationale,
            "parse_error": parse_error,
            "error_type": error_type,
            "error": error,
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


def evaluate_one_safe(
    row: dict[str, Any],
    args: argparse.Namespace,
    out_dir: Path,
    model: Any,
    processor: Any,
) -> dict[str, Any]:
    try:
        return evaluate_one(row, args, out_dir, model, processor)
    except Exception as exc:  # noqa: BLE001
        return make_sample_error_result(row, args, out_dir, exc)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--model", default="")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--source-domain", choices=["", "open", "real_life"], default="")
    parser.add_argument("--big-category", default="")
    parser.add_argument("--mid-category", default="")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument(
        "--max-pixels",
        type=int,
        default=0,
        help="Optional Qwen-VL image area budget. Values below 3136 are invalid; 262144 is a practical smoke-test value.",
    )
    parser.add_argument("--stop-after-first-json", action="store_true")
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--torch-dtype", choices=["auto", "bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--rerun-failed", action="store_true")
    parser.add_argument("--judge", action="store_true")
    parser.add_argument("--judge-base-url", default=os.environ.get("JUDGE_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or "")
    parser.add_argument("--judge-api-key", default=os.environ.get("JUDGE_API_KEY") or os.environ.get("OPENAI_API_KEY") or "")
    parser.add_argument("--judge-model", default=os.environ.get("JUDGE_MODEL") or "gpt-5-mini")
    parser.add_argument("--judge-max-tokens", type=int, default=2048)
    parser.add_argument("--judge-token-param", choices=["max_tokens", "max_completion_tokens"], default="max_tokens")
    parser.add_argument("--judge-timeout", type=int, default=180)
    parser.add_argument("--judge-retries", type=int, default=6)
    parser.add_argument("--judge-retry-base-sleep", type=float, default=8.0)
    parser.add_argument("--no-preflight", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.judge and (not args.judge_base_url or not args.judge_api_key):
        raise SystemExit("Missing judge API settings. Set JUDGE_BASE_URL/JUDGE_API_KEY or pass them explicitly.")
    args.dataset = args.dataset.resolve()
    args.image_root = args.image_root.resolve()
    args.model_path = args.model_path.resolve()
    if not args.model:
        args.model = args.model_path.name
    if 0 < args.max_pixels < 3136:
        raise SystemExit("--max-pixels must be 0 or at least 3136 for Qwen-VL processors; try 262144.")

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

    if args.judge and not args.no_preflight:
        response = preflight_openai_compatible(
            base_url=args.judge_base_url,
            api_key=args.judge_api_key,
            model=args.judge_model,
            timeout=min(args.judge_timeout, 60),
            token_param=args.judge_token_param,
        )
        if not response.get("ok"):
            raise SystemExit(
                "Judge API preflight failed before loading the model: "
                f"status={response.get('status')} error={response_error_message(response)}"
            )

    global torch
    import torch
    from transformers import AutoProcessor

    dtype_map = {
        "auto": "auto",
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    load_kwargs: dict[str, Any] = {
        "device_map": args.device_map,
        "attn_implementation": args.attn_implementation,
        "trust_remote_code": True,
    }
    if args.torch_dtype != "auto":
        load_kwargs["torch_dtype"] = dtype_map[args.torch_dtype]
    model_cls, model_type = model_class_for_checkpoint(args.model_path)
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    model = model_cls.from_pretrained(args.model_path, **load_kwargs)
    model.eval()

    out_dir = args.out_dir.resolve() if args.out_dir else make_output_dir(args.model, args.dataset)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": "run_local_transformers_eval",
        "model": args.model,
        "model_type": model_type,
        "model_path": str(args.model_path),
        "dataset": str(args.dataset),
        "dataset_sha256": sha256_file(args.dataset),
        "image_root": str(args.image_root),
        "rows": len(rows),
        "offset": args.offset,
        "limit": args.limit,
        "source_domain": args.source_domain,
        "big_category": args.big_category,
        "mid_category": args.mid_category,
        "max_new_tokens": args.max_new_tokens,
        "max_pixels": args.max_pixels,
        "stop_after_first_json": args.stop_after_first_json,
        "disable_thinking": args.disable_thinking,
        "torch_dtype": args.torch_dtype,
        "device_map": args.device_map,
        "attn_implementation": args.attn_implementation,
        "judge": args.judge,
        "judge_base_url": args.judge_base_url if args.judge else "",
        "judge_model": args.judge_model if args.judge else "",
        "system_prompt": SYSTEM_PROMPT,
        "judge_system_prompt": JUDGE_SYSTEM_PROMPT if args.judge else "",
        "judge_api_key": "<not saved>" if args.judge else "",
    }
    write_json(out_dir / "config.json", config)
    (out_dir / "prompt.txt").write_text(SYSTEM_PROMPT, encoding="utf-8")

    results: list[dict[str, Any]] = []
    for idx, row in enumerate(rows, 1):
        result = evaluate_one_safe(row, args, out_dir, model, processor)
        results.append(result)
        print(
            json.dumps(
                {
                    "idx": idx,
                    "total": len(rows),
                    "testset_id": row["testset_id"],
                    "answer": result.get("parsed_answer", ""),
                    "judge": result.get("judge_verdict", ""),
                    "elapsed_sec": result.get("elapsed_sec"),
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
