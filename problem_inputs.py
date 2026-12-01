"""Load original questions and validate trajectory-to-question references."""

import json


QUESTION_FIELDS = ("problem", "question", "query", "prompt", "input")


def load_problem_records(path):
    """Read JSONL without dropping rows, preserving zero-based prob_idx values."""
    if not path:
        raise ValueError("--problems must name the original problems JSONL file")
    records = []
    with open(path, encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid problems JSONL at line {line_number}: {exc.msg}"
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(f"Problem at line {line_number} must be a JSON object")
            records.append(record)
    if not records:
        raise ValueError("The original problems file is empty")
    return records


def require_problem_texts(problems, problem_indices):
    """Validate referenced questions before scoring; preserve their text verbatim."""
    if problems is None or len(problems) == 0:
        raise ValueError("Original problem records are required for PRM inputs")
    texts = {}
    for prob_idx in problem_indices:
        if isinstance(prob_idx, bool) or not isinstance(prob_idx, int):
            raise ValueError(f"prob_idx must be a zero-based integer, got {prob_idx!r}")
        if not 0 <= prob_idx < len(problems):
            raise ValueError(
                f"prob_idx {prob_idx} is outside the original problems file "
                f"(expected 0..{len(problems) - 1})"
            )
        record = problems[prob_idx]
        if not isinstance(record, dict):
            raise ValueError(f"Problem {prob_idx} must be a JSON object")
        for field in QUESTION_FIELDS:
            value = record.get(field)
            if isinstance(value, str) and value.strip():
                texts[prob_idx] = value
                break
        else:
            raise ValueError(
                f"Problem {prob_idx} has no nonempty question string in "
                f"{', '.join(QUESTION_FIELDS)}"
            )
    return texts
