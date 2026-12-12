"""Splits a document into retrieval chunks (pure, deterministic).

1. Markdown is cut at headings (`#`…`######`, not inside fenced code); each
   chunk remembers its heading path (`Install > Docker`). Plain text is one
   section.
2. Each section is packed into chunks of about `size` tokens from whole
   paragraphs; an oversized paragraph is split by sentences, then by words.
3. Consecutive chunks of a section share about `overlap` tokens, so an idea
   cut at a boundary is still found whole in one of them.

Token counts are estimated (≈ 4 characters per token): no tokenizer download,
same result for every provider. Keep `size` well under the embedding model's
input limit.
"""

import math
import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

type ContentType = Literal["markdown", "text"]

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")
_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / 4) if text else 0


@dataclass(frozen=True)
class ChunkingOptions:
    size: int = 500
    overlap: int = 75

    def __post_init__(self) -> None:
        if self.size < 20 or not 0 <= self.overlap < self.size // 2:
            raise ValueError("chunk size must be >= 20 and overlap < size / 2")


@dataclass(frozen=True)
class TextChunk:
    heading: str | None
    content: str
    tokens: int


def chunk_document(
    content: str, content_type: ContentType, options: ChunkingOptions
) -> list[TextChunk]:
    sections = _markdown_sections(content) if content_type == "markdown" else [(None, content)]
    return [
        TextChunk(heading, text, estimate_tokens(text))
        for heading, body in sections
        for text in _pack(_units(body, options.size), options)
    ]


def _markdown_sections(content: str) -> list[tuple[str | None, str]]:
    sections: list[tuple[str | None, str]] = []
    path: list[tuple[int, str]] = []
    lines: list[str] = []
    in_fence = False

    def flush() -> None:
        body = "\n".join(lines).strip()
        if body:
            sections.append((" > ".join(title for _, title in path) or None, body))
        lines.clear()

    for line in content.splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
        heading = None if in_fence else _HEADING.match(line)
        if heading:
            flush()
            level = len(heading.group(1))
            path[:] = [(lvl, title) for lvl, title in path if lvl < level]
            path.append((level, heading.group(2)))
        else:
            lines.append(line)
    flush()
    return sections


def _units(body: str, size: int) -> Iterator[str]:
    """Paragraphs, with oversized ones split into sentences, then word windows."""
    for paragraph in re.split(r"\n\s*\n", body):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if estimate_tokens(paragraph) <= size:
            yield paragraph
            continue
        for sentence in _SENTENCE_END.split(paragraph):
            if estimate_tokens(sentence) <= size:
                yield sentence
            else:
                yield from _word_windows(sentence, size)


def _word_windows(text: str, size: int) -> Iterator[str]:
    window: list[str] = []
    for word in text.split():
        if window and estimate_tokens(" ".join([*window, word])) > size:
            yield " ".join(window)
            window = []
        window.append(word)
    if window:
        yield " ".join(window)


def _pack(units: Iterator[str], options: ChunkingOptions) -> Iterator[str]:
    current: list[str] = []
    for unit in units:
        if current and estimate_tokens("\n\n".join([*current, unit])) > options.size:
            yield "\n\n".join(current)
            current = _tail(current, options.overlap)
            # The overlap must leave room for the next unit.
            while current and estimate_tokens("\n\n".join([*current, unit])) > options.size:
                current.pop(0)
        current.append(unit)
    if current:
        yield "\n\n".join(current)


def _tail(units: list[str], overlap: int) -> list[str]:
    """The last units of a chunk that fit in `overlap` tokens."""
    tail: list[str] = []
    for unit in reversed(units):
        if estimate_tokens("\n\n".join([unit, *tail])) > overlap:
            break
        tail.insert(0, unit)
    return tail
