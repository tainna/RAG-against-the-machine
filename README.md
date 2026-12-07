# VLLM 0.10.1 RAG

A local retrieval-augmented generation pipeline for the Python and Markdown
sources in the vLLM 0.10.1 repository. Indexing and retrieval use BM25; answer
generation uses `Qwen/Qwen3-0.6B`.

## Requirements

- Python 3.10 or newer
- `uv`
- The vLLM 0.10.1 source tree at `data/raw/vllm-0.10.1/`
- Optional for answer generation: enough memory to load Qwen3-0.6B and the
  `generation` extra

## Installation

Install the base pipeline and development tools:

```bash
make install
```

Install model dependencies when answer generation is needed:

```bash
uv sync --extra generation --group dev
```

Place or clone the vLLM 0.10.1 repository under `data/raw/vllm-0.10.1/`. The
indexer reads `.py` and `.md` files and writes `data/processed/index.json`.

## CLI

All commands use `uv run python -m src <command>`:

```bash
uv run python -m src index
uv run python -m src search --query="PagedAttention KV cache"
uv run python -m src search_dataset --dataset_path=data/questions.json
uv run python -m src answer --question="How is the KV cache allocated?"
uv run python -m src answer_dataset --dataset_path=data/questions.json
uv run python -m src evaluate --dataset_path=data/questions.json --k=5
```

Commands accept `--index_path`, defaulting to `data/processed/index.json`. The
index command also accepts `--raw_root`. Search results are JSON objects with
`file_path`, `first_character_index`, and `last_character_index`. The final
index is exclusive, so a source range can be used directly as a Python slice.
File paths are project-relative POSIX paths.

Dataset input may be a JSON array, a JSON object containing a `questions`,
`data`, `examples`, or `records` array, or JSON Lines. Each row has a non-empty
`question` (or `query`/`input`) and may contain `sources`, `relevant_sources`,
or `ground_truth` annotations. A source annotation contains `file_path` and
character offsets.

## Retrieval and Evaluation

Python chunks follow top-level AST definition boundaries, falling back to line
splits for oversized blocks. Markdown chunks follow headings, then paragraph
and line boundaries. Every chunk is at most 2,000 characters, and offsets refer
to the original decoded file text. Tokenization retains complete identifiers
and also emits snake_case/camelCase subtokens.

Evaluation reports source-level recall for Markdown documentation and Python
code separately. A prediction counts as a hit when its same-file interval has
IoU greater than `0.05` with a relevant interval. Run `make lint` for flake8 and
mypy checks. The recall targets (80% on docs and 50% on code) and the 200-query
runtime target must be measured against the supplied benchmark dataset and
repository checkout; this workspace does not bundle either corpus or labels.

## Answer Generation

The generator loads `Qwen/Qwen3-0.6B` through Transformers on first use, sends
only retrieved context with a bounded character budget, and validates the
response against the Pydantic `AnswerResponse` model. Model download and
hardware requirements depend on the local Hugging Face and PyTorch setup.
