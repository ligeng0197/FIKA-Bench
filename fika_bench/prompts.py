from __future__ import annotations

from typing import Any


SYSTEM_PROMPT = """You are a visual question answering model for fine-grained recognition.
Answer the user's question using the image.
Return only a JSON object with these keys:
- answer: the most specific answer supported by the image. Prefer the exact fine-grained category, entity, model, species, artifact title, venue, or geographic location when applicable; do not simplify a specific answer into a broader category.
- confidence: a number from 0 to 1
- rationale: one short sentence explaining the visual evidence
"""


JUDGE_SYSTEM_PROMPT = """You are an impartial evaluator for visual question answering.
Your task is to judge whether a model answer is semantically correct compared with the reference answer for the given question.
Be strict about specificity. A model answer is correct only when it identifies the same target as the reference answer, or provides a strictly more specific compatible answer.
If the model answer is broader, more generic, or omits required fine-grained information from the reference answer, it is not correct; use partially_correct or incorrect, but never correct. For example, "Hawker 800 series (BAe 125/Hawker 800)" is not correct for the reference answer "Hawker 800XP".
Accept equivalent translations, casing differences, minor punctuation differences, and harmless formatting differences only when they preserve the same fine-grained target.
For questions that explicitly require exact text matching, mark correct only when the answer text matches the reference answer exactly apart from trivial whitespace.
Return only a JSON object with these keys:
- verdict: one of correct, partially_correct, incorrect, uncertain
- score: a number from 0 to 1
- reason: one short sentence
"""


def build_model_user_text(row: dict[str, Any]) -> str:
    question = str(row.get("question") or row.get("question_original") or "").strip()
    return "\n".join(
        [
            "Question:",
            question,
            "",
            "Return only the JSON object. Do not include Markdown fences.",
        ]
    )


def build_agent_prompt(row: dict[str, Any], staged_tool_path: str = "", image_tool_name: str = "") -> str:
    question = str(row.get("question") or row.get("question_original") or "").strip()
    lines = ["Question:", question, ""]
    if staged_tool_path:
        lines.append(f"Image path for tools: `{staged_tool_path}`.")
        if image_tool_name:
            lines.append(f"Use the {image_tool_name} image tool on this path to inspect the image.")
        else:
            lines.append("Use this path only when a tool or skill requires a local image path.")
        lines.append("The staged filename is an opaque temporary artifact and contains no dataset or class information.")
        lines.append("")
    lines.append("Return only the answer. The answer should be as specific as possible.")
    return "\n".join(lines)
