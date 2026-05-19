from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .dataset import write_json


def normalize_answer(text: Any) -> str:
    value = str(text or "").strip().lower()
    value = re.sub(r"\s+", " ", value)
    value = re.sub(r"[\"'`，。！？、；：,.!?;:()\[\]{}<>]", "", value)
    return value


def is_judge_correct(row: dict[str, Any]) -> bool:
    return str(row.get("judge_verdict", "")).strip().lower() == "correct"


def _empty_group() -> dict[str, Any]:
    return {
        "total": 0,
        "ok": 0,
        "parse_ok": 0,
        "exact_match_norm": 0,
        "contains_match_norm": 0,
        "judge_correct": 0,
        "judge_partially_correct": 0,
        "judge_incorrect": 0,
        "judge_uncertain": 0,
        "judge_missing": 0,
        "accuracy": None,
    }


def _add_to_group(group: dict[str, Any], row: dict[str, Any]) -> None:
    group["total"] += 1
    if row.get("ok"):
        group["ok"] += 1
    if row.get("ok") and not row.get("parse_error"):
        group["parse_ok"] += 1
    if row.get("exact_match_norm"):
        group["exact_match_norm"] += 1
    if row.get("contains_match_norm"):
        group["contains_match_norm"] += 1
    verdict = str(row.get("judge_verdict") or "missing").strip().lower()
    if verdict not in {"correct", "partially_correct", "incorrect", "uncertain"}:
        verdict = "missing"
    group[f"judge_{verdict}"] += 1


def _finalize_group(group: dict[str, Any]) -> None:
    denom = group["total"]
    group["accuracy"] = round(group["judge_correct"] / denom, 6) if denom else None


def summarize_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    overall = _empty_group()
    by_source: dict[str, dict[str, Any]] = {}
    by_big_category: dict[str, dict[str, Any]] = {}
    by_mid_category: dict[str, dict[str, Any]] = {}

    for row in rows:
        _add_to_group(overall, row)
        source_key = str(row.get("source_domain") or "unknown")
        big_key = f"{row.get('big_category_en', '')}/{row.get('big_category_zh', '')}".strip("/")
        mid_key = (
            f"{row.get('big_category_en', '')}/{row.get('big_category_zh', '')}"
            f"::{row.get('mid_category_en', '')}/{row.get('mid_category_zh', '')}"
        ).strip(":").strip("/")
        by_source.setdefault(source_key, _empty_group())
        by_big_category.setdefault(big_key, _empty_group())
        by_mid_category.setdefault(mid_key, _empty_group())
        _add_to_group(by_source[source_key], row)
        _add_to_group(by_big_category[big_key], row)
        _add_to_group(by_mid_category[mid_key], row)

    _finalize_group(overall)
    for mapping in (by_source, by_big_category, by_mid_category):
        for group in mapping.values():
            _finalize_group(group)
    return {
        "overall": overall,
        "by_source": by_source,
        "by_big_category": by_big_category,
        "by_mid_category": by_mid_category,
    }


def write_summary(out_dir: Path, rows: list[dict[str, Any]], extra: dict[str, Any] | None = None) -> None:
    summary = summarize_results(rows)
    if extra:
        summary = {"config": extra, **summary}
    write_json(out_dir / "summary.json", summary)

    lines = ["dimension\tgroup\ttotal\tok\tjudge_correct\taccuracy"]
    for dimension, mapping in [
        ("source", summary["by_source"]),
        ("big_category", summary["by_big_category"]),
        ("mid_category", summary["by_mid_category"]),
    ]:
        for key, group in sorted(mapping.items()):
            lines.append(
                "\t".join(
                    [
                        dimension,
                        key,
                        str(group["total"]),
                        str(group["ok"]),
                        str(group["judge_correct"]),
                        "" if group["accuracy"] is None else f"{group['accuracy']:.6f}",
                    ]
                )
            )
    (out_dir / "summary.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
