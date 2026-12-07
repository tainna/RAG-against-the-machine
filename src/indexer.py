import json
import os
import tempfile
import time
from pathlib import Path

from tqdm import tqdm

from .chunking import chunk_markdown, chunk_python
from .models import Chunk


INDEX_VERSION = 1
DEFAULT_RAW_ROOT = Path("data/raw/vllm-0.10.1")
DEFAULT_INDEX_PATH = Path("data/processed/index.json")


def build_index(
    raw_root: str | Path = DEFAULT_RAW_ROOT,
    index_path: str | Path = DEFAULT_INDEX_PATH,
) -> dict[str, int | float]:
    root = Path(raw_root)
    if not root.is_dir():
        raise FileNotFoundError(f"raw corpus directory not found: {root}")
    files = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix in {".py", ".md"}
    )
    if not files:
        raise ValueError(f"no .py or .md files found under {root}")

    started = time.monotonic()
    chunks: list[Chunk] = []
    for path in tqdm(files, desc="Indexing", unit="file"):
        source = path.read_bytes().decode("utf-8")
        try:
            relative_path = path.resolve().relative_to(Path.cwd().resolve()).as_posix()
        except ValueError:
            relative_path = path.relative_to(root).as_posix()
        if path.suffix == ".py":
            chunks.extend(chunk_python(source, relative_path))
        else:
            chunks.extend(chunk_markdown(source, relative_path))

    destination = Path(index_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": INDEX_VERSION,
        "documents": [chunk.model_dump(mode="json") for chunk in chunks],
    }
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent, delete=False
        ) as temporary_file:
            temporary_path = temporary_file.name
            json.dump(payload, temporary_file, ensure_ascii=False)
        os.replace(temporary_path, destination)
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)

    return {
        "files": len(files),
        "chunks": len(chunks),
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }


def load_index(index_path: str | Path = DEFAULT_INDEX_PATH) -> list[Chunk]:
    path = Path(index_path)
    if not path.is_file():
        raise FileNotFoundError(f"index file not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("version") != INDEX_VERSION:
            raise ValueError("unsupported index version")
        documents = payload["documents"]
        return [Chunk.model_validate(document) for document in documents]
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"malformed index JSON: {error}") from error
