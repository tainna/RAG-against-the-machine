import json
from pathlib import Path
from typing import Any

from .models import MinimalSource
from .retriever import BM25Retriever


def load_dataset(dataset_path: str | Path) -> list[dict[str, Any]]:
    path = Path(dataset_path)
    if not path.is_file():
        raise FileNotFoundError(f"dataset file not found: {path}")
    try:
        if path.suffix.lower() == ".jsonl":
            payload: Any = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        else:
            payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"malformed dataset JSON: {error}") from error

    if isinstance(payload, dict):
        for key in ("questions", "data", "examples", "records"):
            if isinstance(payload.get(key), list):
                payload = payload[key]
                break
        else:
            payload = [payload]
    if not isinstance(payload, list) or not all(
        isinstance(row, dict) for row in payload
    ):
        raise ValueError("dataset must contain a list of question objects")
    return payload


def question_from_row(row: dict[str, Any]) -> str:
    for key in ("question", "query", "input", "prompt"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise ValueError("dataset row has no non-empty question/query/input")


def sources_from_row(row: dict[str, Any]) -> list[MinimalSource]:
    raw_sources: Any = None
    for key in ("sources", "relevant_sources", "ground_truth", "source"):
        if key in row:
            raw_sources = row[key]
            break
    if raw_sources is None and any(
        key in row
        for key in ("first_character_index", "start_index", "start_char", "start")
    ):
        raw_sources = [row]
    if isinstance(raw_sources, dict):
        raw_sources = raw_sources.get("sources", [raw_sources])
    if not isinstance(raw_sources, list):
        return []

    sources: list[MinimalSource] = []
    for raw in raw_sources:
        try:
            if isinstance(raw, (list, tuple)) and len(raw) >= 3:
                source = MinimalSource(
                    file_path=str(raw[0]),
                    first_character_index=int(raw[1]),
                    last_character_index=int(raw[2]),
                )
            elif isinstance(raw, dict):
                source = MinimalSource(
                    file_path=str(raw.get("file_path", raw.get("path", ""))),
                    first_character_index=int(str(
                        raw.get(
                            "first_character_index",
                            raw.get(
                                "start_index",
                                raw.get("start_char", raw.get("start", -1)),
                            ),
                        )
                    )),
                    last_character_index=int(str(
                        raw.get(
                            "last_character_index",
                            raw.get(
                                "end_index", raw.get("end_char", raw.get("end", -1))
                            ),
                        )
                    )),
                )
            else:
                continue
            sources.append(source)
        except (TypeError, ValueError):
            continue
    return sources


def interval_iou(left: MinimalSource, right: MinimalSource) -> float:
    if left.file_path != right.file_path:
        return 0.0
    intersection = max(
        0,
        min(left.last_character_index, right.last_character_index)
        - max(left.first_character_index, right.first_character_index),
    )
    union = max(left.last_character_index, right.last_character_index) - min(
        left.first_character_index, right.first_character_index
    )
    return intersection / union if union else 0.0


def evaluate_dataset(
    retriever: BM25Retriever,
    rows: list[dict[str, Any]],
    k: int = 5,
    iou_threshold: float = 0.05,
) -> dict[str, Any]:
    if k < 1:
        raise ValueError("k must be at least 1")
    if not 0 <= iou_threshold <= 1:
        raise ValueError("iou_threshold must be between 0 and 1")
    totals = {"docs": 0, "code": 0}
    hits = {"docs": 0, "code": 0}
    for row in rows:
        question = question_from_row(row)
        predicted = retriever.search(question, k)
        for expected in sources_from_row(row):
            category = "code" if expected.file_path.endswith(".py") else "docs"
            totals[category] += 1
            if any(
                interval_iou(expected, result) > iou_threshold for result in predicted
            ):
                hits[category] += 1
    return {
        "k": k,
        "iou_threshold": iou_threshold,
        "docs": {
            "hits": hits["docs"],
            "total": totals["docs"],
            "recall": _ratio(hits["docs"], totals["docs"]),
        },
        "code": {
            "hits": hits["code"],
            "total": totals["code"],
            "recall": _ratio(hits["code"], totals["code"]),
        },
        "questions": len(rows),
    }


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0
