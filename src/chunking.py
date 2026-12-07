import ast
import re
from collections.abc import Iterable

from .models import Chunk


DEFAULT_MAX_CHARS = 2000
_HEADING_RE = re.compile(r"^#{1,6}\s+", re.MULTILINE)


def _split_text(
    text: str,
    base_offset: int,
    max_chars: int,
    prefer_paragraphs: bool = False,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            boundary = (
                text.rfind("\n\n", start, end) if prefer_paragraphs else -1
            )
            if boundary <= start:
                boundary = text.rfind("\n", start, end)
            if boundary > start:
                paragraph_break = text[boundary:boundary + 2] == "\n\n"
                end = boundary + (2 if prefer_paragraphs and paragraph_break else 1)
        piece = text[start:end]
        if piece:
            chunks.append(
                Chunk(
                    file_path="",
                    first_character_index=base_offset + start,
                    last_character_index=base_offset + end,
                    text=piece,
                )
            )
        start = end
    return chunks


def _pack_sections(
    text: str,
    file_path: str,
    boundaries: Iterable[int],
    max_chars: int,
    prefer_paragraphs: bool = False,
) -> list[Chunk]:
    starts = sorted(set([0, *boundaries, len(text)]))
    result: list[Chunk] = []
    pending_start: int | None = None
    pending_end = 0

    def flush_pending() -> None:
        nonlocal pending_start
        if pending_start is None:
            return
        result.extend(
            _split_text(
                text[pending_start:pending_end],
                pending_start,
                max_chars,
                prefer_paragraphs,
            )
        )
        pending_start = None

    for start, end in zip(starts, starts[1:]):
        if start == end:
            continue
        if end - start > max_chars:
            flush_pending()
            result.extend(
                _split_text(text[start:end], start, max_chars, prefer_paragraphs)
            )
            continue
        if pending_start is None:
            pending_start = start
            pending_end = end
        elif end - pending_start <= max_chars:
            pending_end = end
        else:
            flush_pending()
            pending_start = start
            pending_end = end
    flush_pending()
    return [chunk.model_copy(update={"file_path": file_path}) for chunk in result]


def chunk_python(
    source: str,
    file_path: str = "",
    max_chars: int = DEFAULT_MAX_CHARS,
) -> list[Chunk]:
    if not 1 <= max_chars <= DEFAULT_MAX_CHARS:
        raise ValueError("max_chars must be between 1 and 2000")
    try:
        tree = ast.parse(source)
        boundaries = [
            _line_offset(source, node.lineno)
            for node in tree.body
            if hasattr(node, "lineno")
        ]
    except (SyntaxError, ValueError):
        boundaries = [match.start() for match in re.finditer(r"(?m)^", source)]
    return _pack_sections(source, file_path, boundaries, max_chars)


def chunk_markdown(
    source: str,
    file_path: str = "",
    max_chars: int = DEFAULT_MAX_CHARS,
) -> list[Chunk]:
    if not 1 <= max_chars <= DEFAULT_MAX_CHARS:
        raise ValueError("max_chars must be between 1 and 2000")
    boundaries = [match.start() for match in _HEADING_RE.finditer(source)]
    return _pack_sections(
        source, file_path, boundaries, max_chars, prefer_paragraphs=True
    )


def _line_offset(source: str, line_number: int) -> int:
    offset = 0
    for _ in range(line_number - 1):
        newline = source.find("\n", offset)
        if newline < 0:
            return len(source)
        offset = newline + 1
    return offset
