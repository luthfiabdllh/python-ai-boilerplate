"""Command line entrypoints (same configuration and code path as the API).

    python -m app.cli rag-ingest <dir> --namespace kb

`rag-ingest`: bulk ingest from a folder.

Each `.md` / `.txt` file becomes a document whose `externalId` is its path
relative to `<dir>` and whose title is its first heading (or file name).
Unchanged files are skipped by content hash, so re-running is cheap. Uses the
`.env` configuration as the API.
"""

import argparse
import asyncio
import sys
from pathlib import Path

from app.core.config import Settings
from app.main import create_app
from app.modules.rag.application.commands import IngestDocument
from app.modules.rag.domain.chunking import ContentType


def _title(path: Path, content: str) -> str:
    for line in content.splitlines():
        if line.startswith("# "):
            return line.removeprefix("# ").strip()
    return path.stem.replace("-", " ").replace("_", " ")


def _files(directory: Path, pattern: str) -> list[Path]:
    return sorted(
        path
        for path in directory.glob(pattern)
        if path.suffix in {".md", ".markdown", ".txt"} and path.is_file()
    )


async def ingest(directory: Path, namespace: str, pattern: str) -> int:
    settings = Settings(modules=["rag"], log_level="WARNING")
    app = create_app(settings)
    failures = 0
    async with app.router.lifespan_context(app):
        bus = app.state.container.command_bus
        for path in _files(directory, pattern):
            content = await asyncio.to_thread(path.read_text, encoding="utf-8")
            content_type: ContentType = "text" if path.suffix == ".txt" else "markdown"
            external_id = path.relative_to(directory).as_posix()
            try:
                result = await bus.execute(
                    IngestDocument(
                        namespace=namespace,
                        external_id=external_id,
                        title=_title(path, content),
                        content=content,
                        content_type=content_type,
                    )
                )
            except Exception as exc:  # report and continue with the next file
                failures += 1
                print(f"failed     {external_id}: {exc}", file=sys.stderr)
                continue
            print(f"{result.status:<10} {external_id} ({result.document.chunk_count} chunks)")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest_parser = commands.add_parser(
        "rag-ingest", help="ingest every .md/.txt file of a folder into the rag module"
    )
    ingest_parser.add_argument("directory", type=Path)
    ingest_parser.add_argument("--namespace", required=True)
    ingest_parser.add_argument("--glob", default="**/*", help="file pattern (default: **/*)")
    args = parser.parse_args()
    failures = asyncio.run(ingest(args.directory, args.namespace, args.glob))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
