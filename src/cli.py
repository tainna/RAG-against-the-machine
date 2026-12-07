import json
from typing import Any

from .evaluate import (
    evaluate_dataset,
    load_dataset,
    question_from_row,
)
from .generator import DEFAULT_MODEL, QwenGenerator
from .indexer import DEFAULT_INDEX_PATH, DEFAULT_RAW_ROOT, build_index
from .retriever import BM25Retriever


def index(
    raw_root: str = str(DEFAULT_RAW_ROOT),
    index_path: str = str(DEFAULT_INDEX_PATH),
) -> None:
    _run(lambda: build_index(raw_root, index_path))


def search(
    query: str,
    k: int = 5,
    index_path: str = str(DEFAULT_INDEX_PATH),
) -> None:
    def action() -> list[dict[str, Any]]:
        if not query.strip():
            raise ValueError("query must not be empty")
        return [
            source.model_dump(mode="json")
            for source in BM25Retriever.from_index(index_path).search(query, k)
        ]

    _run(action)


def search_dataset(
    dataset_path: str,
    k: int = 5,
    index_path: str = str(DEFAULT_INDEX_PATH),
) -> None:
    def action() -> list[dict[str, Any]]:
        retriever = BM25Retriever.from_index(index_path)
        rows = load_dataset(dataset_path)
        results = []
        for row in rows:
            question = question_from_row(row)
            results.append(
                {
                    "question": question,
                    "sources": [
                        source.model_dump(mode="json")
                        for source in retriever.search(question, k)
                    ],
                }
            )
        return results

    _run(action)


def answer(
    question: str,
    k: int = 5,
    index_path: str = str(DEFAULT_INDEX_PATH),
    model_name: str = DEFAULT_MODEL,
    max_new_tokens: int = 512,
) -> None:
    def action() -> dict[str, Any]:
        if not question.strip():
            raise ValueError("question must not be empty")
        retriever = BM25Retriever.from_index(index_path)
        response = QwenGenerator(model_name).answer(
            question, retriever.retrieve(question, k), max_new_tokens
        )
        return response.model_dump(mode="json")

    _run(action)


def answer_dataset(
    dataset_path: str,
    k: int = 5,
    index_path: str = str(DEFAULT_INDEX_PATH),
    model_name: str = DEFAULT_MODEL,
    max_new_tokens: int = 512,
) -> None:
    def action() -> list[dict[str, Any]]:
        retriever = BM25Retriever.from_index(index_path)
        rows = load_dataset(dataset_path)
        generator = QwenGenerator(model_name)
        results = []
        for row in rows:
            question = question_from_row(row)
            response = generator.answer(
                question, retriever.retrieve(question, k), max_new_tokens
            )
            results.append(
                {"question": question, "response": response.model_dump(mode="json")}
            )
        return results

    _run(action)


def evaluate(
    dataset_path: str,
    k: int = 5,
    index_path: str = str(DEFAULT_INDEX_PATH),
    iou_threshold: float = 0.05,
) -> None:
    def action() -> dict[str, Any]:
        retriever = BM25Retriever.from_index(index_path)
        return evaluate_dataset(retriever, load_dataset(dataset_path), k, iou_threshold)

    _run(action)


def _run(action: Any) -> None:
    try:
        _emit(action())
    except (
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        json.JSONDecodeError,
    ) as error:
        _emit({"error": str(error)})


def _emit(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def main() -> None:
    import fire

    commands = {
        "index": index,
        "search": search,
        "search_dataset": search_dataset,
        "answer": answer,
        "answer_dataset": answer_dataset,
        "evaluate": evaluate,
    }
    try:
        fire.Fire(commands)
    except (Exception, SystemExit) as error:
        _emit({"error": str(error) or "invalid command"})
