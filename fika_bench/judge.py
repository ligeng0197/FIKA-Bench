from __future__ import annotations

from pathlib import Path
from typing import Any

from .api import (
    build_judge_payload,
    call_openai_compatible,
    extract_chat_content,
    parse_json_object,
    response_error_message,
)
from .dataset import write_json


def run_judge(
    *,
    row: dict[str, Any],
    result: dict[str, Any],
    out_dir: Path,
    base_url: str,
    api_key: str,
    judge_model: str,
    max_tokens: int,
    token_param: str,
    timeout: int,
    retries: int,
    retry_base_sleep: float,
    force: bool = False,
    resume: bool = True,
) -> dict[str, Any]:
    testset_id = row["testset_id"]
    raw_output_path = out_dir / "raw_judge_outputs" / f"{testset_id}.json"
    judge_result_path = out_dir / "judge_results" / f"{testset_id}.json"
    if resume and not force and raw_output_path.exists() and judge_result_path.exists():
        judge_result = _read_json(judge_result_path)
        if judge_result.get("judge_ok") and judge_result.get("judge_verdict") and not judge_result.get("judge_parse_error"):
            result.update(judge_result)
            return result

    payload = build_judge_payload(row, result, judge_model, max_tokens, token_param)
    write_json(
        out_dir / "raw_judge_inputs" / f"{testset_id}.json",
        {
            "testset_id": testset_id,
            "record_id": row.get("record_id", ""),
            "sample_id": row.get("sample_id", ""),
            "source_domain": row.get("source_domain", ""),
            "source_group": row.get("source_group", ""),
            "judge_endpoint": base_url.rstrip("/") + "/chat/completions",
            "judge_payload": payload,
        },
    )
    response = call_openai_compatible(base_url, api_key, payload, timeout, retries, retry_base_sleep)
    write_json(raw_output_path, response)

    body = response.get("body") or {}
    content = extract_chat_content(body)
    parsed, parse_error = parse_json_object(content)
    verdict = ""
    score = None
    reason = ""
    if parsed:
        verdict = str(parsed.get("verdict", "")).strip()
        score = parsed.get("score")
        reason = str(parsed.get("reason", "")).strip()
    judge_result = {
        "judge_ok": response.get("ok", False),
        "judge_status": response.get("status"),
        "judge_elapsed_sec": response.get("elapsed_sec"),
        "judge_model_requested": judge_model,
        "judge_model_returned": body.get("model", "") if isinstance(body, dict) else "",
        "judge_raw_content": content,
        "judge_verdict": verdict,
        "judge_score": score,
        "judge_reason": reason,
        "judge_error": "" if response.get("ok", False) else response_error_message(response),
        "judge_parse_error": parse_error,
        "raw_judge_input_path": f"raw_judge_inputs/{testset_id}.json",
        "raw_judge_output_path": f"raw_judge_outputs/{testset_id}.json",
    }
    write_json(judge_result_path, judge_result)
    result.update(judge_result)
    write_json(out_dir / "per_sample_results" / f"{testset_id}.json", result)
    return result


def run_judge_safe(**kwargs: Any) -> dict[str, Any]:
    row = kwargs["row"]
    result = kwargs["result"]
    out_dir = kwargs["out_dir"]
    judge_model = kwargs["judge_model"]
    testset_id = row["testset_id"]
    try:
        return run_judge(**kwargs)
    except Exception as exc:  # noqa: BLE001
        judge_result = {
            "judge_ok": False,
            "judge_status": None,
            "judge_elapsed_sec": None,
            "judge_model_requested": judge_model,
            "judge_model_returned": "",
            "judge_raw_content": "",
            "judge_verdict": "",
            "judge_score": None,
            "judge_reason": "",
            "judge_error": str(exc),
            "judge_error_type": type(exc).__name__,
            "judge_parse_error": f"exception: {type(exc).__name__}: {exc}",
            "raw_judge_input_path": f"raw_judge_inputs/{testset_id}.json",
            "raw_judge_output_path": f"raw_judge_outputs/{testset_id}.json",
        }
        write_json(out_dir / "judge_results" / f"{testset_id}.json", judge_result)
        result.update(judge_result)
        write_json(out_dir / "per_sample_results" / f"{testset_id}.json", result)
        return result


def _read_json(path: Path) -> dict[str, Any]:
    import json

    return json.loads(path.read_text(encoding="utf-8"))
