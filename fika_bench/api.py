from __future__ import annotations

import base64
import json
import mimetypes
import re
import time
import urllib.error
import urllib.request
from io import BytesIO
from pathlib import Path
from typing import Any

from .dataset import sha256_bytes
from .prompts import JUDGE_SYSTEM_PROMPT, SYSTEM_PROMPT, build_model_user_text


RETRY_STATUSES = {429, 500, 502, 503, 504}
AUTH_FAILURE_STATUSES = {401, 403}


def response_error_message(response: dict[str, Any]) -> str:
    body = response.get("body")
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict):
            message = error.get("message") or error.get("type") or error.get("code")
            if message:
                return str(message)
        if body.get("raw_text"):
            return str(body["raw_text"])[:500]
    if response.get("error"):
        return str(response["error"])
    status = response.get("status")
    return f"HTTP status {status}" if status else "request failed"


def build_text_probe_payload(model: str, max_tokens: int = 16, token_param: str = "max_tokens") -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "user", "content": "Reply with OK."},
        ],
        "temperature": 0,
    }
    payload[token_param] = max_tokens
    return payload


def preflight_openai_compatible(
    *,
    base_url: str,
    api_key: str,
    model: str,
    timeout: int,
    token_param: str = "max_tokens",
) -> dict[str, Any]:
    payload = build_text_probe_payload(model, token_param=token_param)
    return call_openai_compatible(base_url, api_key, payload, timeout, retries=0, retry_base_sleep=0)


def parse_json_object(content: str) -> tuple[dict[str, Any] | None, str]:
    text = (content or "").strip()
    if not text:
        return None, "empty"
    try:
        value = json.loads(text)
        return (value, "") if isinstance(value, dict) else (None, "json_not_object")
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        return None, "no_json_object"
    try:
        value = json.loads(match.group(0))
        return (value, "") if isinstance(value, dict) else (None, "json_not_object")
    except json.JSONDecodeError as exc:
        return None, f"json_decode_error: {exc}"


def image_data_url(path: Path, max_long_side: int = 0, jpeg_quality: int = 90) -> tuple[str, dict[str, Any]]:
    data = path.read_bytes()
    mime = mimetypes.guess_type(str(path))[0] or "image/jpeg"
    sent_data = data
    sent_mime = mime
    transform: dict[str, Any] = {"resized": False}
    if max_long_side > 0:
        try:
            from PIL import Image, ImageOps
        except ImportError as exc:
            raise RuntimeError("Pillow is required when --api-image-max-long-side is used.") from exc

        with Image.open(BytesIO(data)) as image:
            image = ImageOps.exif_transpose(image)
            original_width, original_height = image.size
            transform.update(
                {
                    "original_width": original_width,
                    "original_height": original_height,
                    "max_long_side": max_long_side,
                    "jpeg_quality": jpeg_quality,
                }
            )
            if max(original_width, original_height) > max_long_side:
                image = image.convert("RGB")
                image.thumbnail((max_long_side, max_long_side), Image.Resampling.LANCZOS)
                buffer = BytesIO()
                image.save(buffer, format="JPEG", quality=jpeg_quality, optimize=True)
                sent_data = buffer.getvalue()
                sent_mime = "image/jpeg"
                transform.update({"resized": True, "sent_width": image.size[0], "sent_height": image.size[1]})
            else:
                transform.update({"sent_width": original_width, "sent_height": original_height})
    meta = {
        "mime": mime,
        "sha256": sha256_bytes(data),
        "bytes": len(data),
        "api_mime": sent_mime,
        "api_sha256": sha256_bytes(sent_data),
        "api_bytes": len(sent_data),
        "api_transform": transform,
    }
    return f"data:{sent_mime};base64,{base64.b64encode(sent_data).decode('ascii')}", meta


def build_vlm_payload(
    row: dict[str, Any],
    image_url: str,
    model: str,
    max_tokens: int,
    token_param: str = "max_tokens",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": build_model_user_text(row)},
                    {"type": "image_url", "image_url": {"url": image_url, "detail": "high"}},
                ],
            },
        ],
        "temperature": 0,
    }
    payload[token_param] = max_tokens
    return payload


def build_judge_payload(
    row: dict[str, Any],
    result: dict[str, Any],
    judge_model: str,
    max_tokens: int,
    token_param: str = "max_tokens",
) -> dict[str, Any]:
    user_text = json.dumps(
        {
            "question": row.get("question", ""),
            "reference_answer": row.get("answer", ""),
            "model_answer": result.get("parsed_answer") or result.get("prediction") or "",
            "model_raw_content": result.get("raw_content") or result.get("raw_response") or "",
            "model_rationale": result.get("parsed_rationale", ""),
        },
        ensure_ascii=False,
        indent=2,
    )
    payload: dict[str, Any] = {
        "model": judge_model,
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ],
        "temperature": 0,
    }
    payload[token_param] = max_tokens
    return payload


def scrub_image_payload(payload: dict[str, Any], image_meta: dict[str, Any]) -> dict[str, Any]:
    scrubbed = json.loads(json.dumps(payload, ensure_ascii=False))
    content = scrubbed["messages"][1]["content"]
    for item in content:
        if item.get("type") == "image_url":
            item["image_url"]["url"] = (
                f"<image bytes omitted; api_sha256={image_meta.get('api_sha256', image_meta['sha256'])}; "
                f"original_sha256={image_meta['sha256']}; relpath={image_meta.get('relpath', '')}>"
            )
    return scrubbed


def call_openai_compatible_once(base_url: str, api_key: str, payload: dict[str, Any], timeout: int) -> dict[str, Any]:
    def send(request_payload: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(request_payload, ensure_ascii=False).encode("utf-8"),
            method="POST",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            text = response.read().decode("utf-8", "replace")
            try:
                body = json.loads(text)
            except json.JSONDecodeError:
                body = {"raw_text": text}
            return {"ok": True, "status": response.status, "body": body}

    started = time.time()
    try:
        result = send(payload)
        result["elapsed_sec"] = round(time.time() - started, 3)
        return result
    except urllib.error.HTTPError as exc:
        text = exc.read().decode("utf-8", "replace")
        try:
            body = json.loads(text)
        except json.JSONDecodeError:
            body = {"raw_text": text}
        lower_text = text.lower()
        if exc.code == 400 and "max_tokens" in payload and "max_completion_tokens" in lower_text:
            retry_payload = dict(payload)
            retry_payload["max_completion_tokens"] = retry_payload.pop("max_tokens")
            try:
                result = send(retry_payload)
                result["elapsed_sec"] = round(time.time() - started, 3)
                result["token_param_retry"] = "max_completion_tokens"
                return result
            except Exception:
                pass
        return {"ok": False, "status": exc.code, "elapsed_sec": round(time.time() - started, 3), "body": body}
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "status": None,
            "elapsed_sec": round(time.time() - started, 3),
            "error_type": type(exc).__name__,
            "error": str(exc),
        }


def call_openai_compatible(
    base_url: str,
    api_key: str,
    payload: dict[str, Any],
    timeout: int,
    retries: int,
    retry_base_sleep: float,
) -> dict[str, Any]:
    attempts = []
    for attempt in range(retries + 1):
        response = call_openai_compatible_once(base_url, api_key, payload, timeout)
        attempts.append(response)
        retryable = response.get("status") in RETRY_STATUSES or response.get("status") is None
        if response.get("ok") or not retryable or attempt >= retries:
            final = dict(response)
            final["attempt_count"] = len(attempts)
            final["attempts"] = attempts
            return final
        time.sleep(retry_base_sleep * min(8, 2**attempt))
    final = dict(attempts[-1])
    final["attempt_count"] = len(attempts)
    final["attempts"] = attempts
    return final


def extract_chat_content(response_body: Any) -> str:
    if not isinstance(response_body, dict):
        return ""
    choices = response_body.get("choices")
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    return str(message.get("content") or "")
