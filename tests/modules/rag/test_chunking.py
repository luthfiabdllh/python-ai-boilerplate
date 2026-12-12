import itertools
import re

import pytest

from app.modules.rag.domain.chunking import ChunkingOptions, chunk_document, estimate_tokens

MARKDOWN = """# Install

Intro paragraph.

## Docker

Run `docker compose up`.

```bash
# not a heading inside code
make dev
```

## Local

Use uv.

# Usage

Call the API.
"""


def test_markdown_is_split_by_heading_with_its_path() -> None:
    chunks = chunk_document(MARKDOWN, "markdown", ChunkingOptions(size=200, overlap=20))
    assert [c.heading for c in chunks] == [
        "Install",
        "Install > Docker",
        "Install > Local",
        "Usage",
    ]
    assert "# not a heading inside code" in chunks[1].content


def test_text_is_one_section_without_heading() -> None:
    chunks = chunk_document("# Not a heading\n\nplain", "text", ChunkingOptions())
    assert [(c.heading, c.content) for c in chunks] == [(None, "# Not a heading\n\nplain")]


def test_long_sections_respect_the_size_and_overlap() -> None:
    paragraphs = [f"Paragraph {i} " + "word " * 30 for i in range(20)]  # ~41 tokens each
    options = ChunkingOptions(size=100, overlap=45)  # overlap = whole units that fit
    chunks = chunk_document("\n\n".join(paragraphs), "text", options)

    assert len(chunks) > 1
    assert all(c.tokens <= options.size for c in chunks)
    for previous, current in itertools.pairwise(chunks):
        last_paragraph = previous.content.split("\n\n")[-1]
        assert current.content.startswith(last_paragraph)  # overlap carried over


def test_oversized_paragraph_is_split_by_sentences_then_words() -> None:
    sentence = "This is a sentence with several words. "
    words = "x" * 10 + " " + "y" * 10 + " "
    text = sentence * 40 + words * 200
    chunks = chunk_document(text, "text", ChunkingOptions(size=50, overlap=0))
    assert all(c.tokens <= 50 for c in chunks)
    assert _squash("".join(c.content for c in chunks)) == _squash(text)


def test_empty_content_has_no_chunks() -> None:
    assert chunk_document("  \n\n ", "markdown", ChunkingOptions()) == []


def test_estimate_tokens() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2


@pytest.mark.parametrize(("size", "overlap"), [(10, 0), (100, 50), (100, -1)])
def test_invalid_options(size: int, overlap: int) -> None:
    with pytest.raises(ValueError, match="chunk size"):
        ChunkingOptions(size=size, overlap=overlap)


def _squash(value: str) -> str:
    return re.sub(r"\s+", "", value)
