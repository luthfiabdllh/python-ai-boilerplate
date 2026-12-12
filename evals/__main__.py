"""`python -m evals [--smoke] [--suite chat|rag|all] [--min-score 0.8]`

Prints a report per dataset and exits non-zero when the share of passed
assertions is below `--min-score` (except in `--smoke` mode, which uses mock
models and only proves the evals still run).
"""

import argparse
import asyncio
import os
import sys
from typing import Any

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
os.environ.setdefault("PYDANTIC_AI_NO_VERSION_CHECK", "1")

from evals.chat_tasks import classify_dataset, classify_task, summarize_dataset, summarize_task
from evals.harness import api
from evals.rag_answers import ingest_corpus, rag_dataset, rag_task


def pass_rate(report: Any) -> float:
    results = [assertion.value for case in report.cases for assertion in case.assertions.values()]
    failures = len(report.failures)
    total = len(results) + failures
    return sum(results) / total if total else 0.0


async def run(suite: str, *, smoke: bool, min_score: float) -> bool:
    ok = True
    async with api(smoke=smoke) as client:
        runs: list[tuple[Any, Any]] = []
        if suite in ("chat", "all"):
            runs += [
                (classify_dataset, classify_task(client)),
                (summarize_dataset, summarize_task(client)),
            ]
        if suite in ("rag", "all"):
            await ingest_corpus(client)
            runs.append((rag_dataset, rag_task(client)))
        for dataset, task in runs:
            report = await dataset.evaluate(task, max_concurrency=4, progress=False)
            report.print(include_input=True, include_output=False)
            score = pass_rate(report)
            verdict = "ok" if score >= min_score else "BELOW THRESHOLD"
            summary = f"{score:.0%} of assertions passed ({verdict}, min {min_score:.0%})"
            print(f"{dataset.name}: {summary}\n")
            ok = ok and score >= min_score
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m evals")
    parser.add_argument("--suite", choices=["chat", "rag", "all"], default="all")
    parser.add_argument("--smoke", action="store_true", help="mock models; never fails on scores")
    parser.add_argument("--min-score", type=float, default=0.8)
    args = parser.parse_args()
    ok = asyncio.run(run(args.suite, smoke=args.smoke, min_score=args.min_score))
    sys.exit(0 if ok or args.smoke else 1)


if __name__ == "__main__":
    main()
