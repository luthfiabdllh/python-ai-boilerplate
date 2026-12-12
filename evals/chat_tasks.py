"""Chat tasks: does `classify` pick the right label, does `summarize` follow its rules?

Add real examples from your project (anonymised): evals are only as good as
their cases. Bump the task `version` when a prompt changes and compare runs.
"""

from dataclasses import dataclass
from typing import Any

import httpx
from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import EqualsExpected, Evaluator, EvaluatorContext

from evals.harness import data

TICKET_LABELS = ["billing", "technical", "account", "other"]

classify_dataset = Dataset[dict[str, Any], str, None](
    name="chat.classify",
    cases=[
        Case(
            name="refund",
            inputs={"text": "I was charged twice this month, please refund one payment."},
            expected_output="billing",
        ),
        Case(
            name="invoice-id",
            inputs={"text": "Tolong kirim ulang faktur bulan Oktober ke email kantor saya."},
            expected_output="billing",
        ),
        Case(
            name="error-500",
            inputs={"text": "The dashboard shows error 500 every time I export a report."},
            expected_output="technical",
        ),
        Case(
            name="app-crash",
            inputs={
                "text": "Aplikasi langsung tertutup sendiri setelah saya update ke versi terbaru."
            },
            expected_output="technical",
        ),
        Case(
            name="password",
            inputs={"text": "I can't log in, the password reset email never arrives."},
            expected_output="account",
        ),
        Case(
            name="delete-account",
            inputs={"text": "Bagaimana cara menghapus akun saya secara permanen?"},
            expected_output="account",
        ),
        Case(
            name="feedback",
            inputs={"text": "Just wanted to say the new design looks great!"},
            expected_output="other",
        ),
    ],
    evaluators=[EqualsExpected()],
)


@dataclass
class FollowsSummaryRules(Evaluator[dict[str, Any], dict[str, Any], None]):
    """Title short, summary present, no more bullets than asked for."""

    def evaluate(
        self, ctx: EvaluatorContext[dict[str, Any], dict[str, Any], None]
    ) -> dict[str, bool]:
        output = ctx.output
        return {
            "title_short": 0 < len(output["title"].split()) <= 10,
            "has_summary": bool(output["summary"].strip()),
            "bullet_limit": 0 < len(output["bullets"]) <= ctx.inputs.get("maxBullets", 5),
        }


ARTICLE = (
    "The city council approved a new cycling plan on Monday. It adds 40 km of protected "
    "bike lanes over three years, starting with the routes to the two largest schools. "
    "The plan costs 12 million and is funded by the regional transport budget. Shop owners "
    "on Main Street asked for delivery zones, which the council promised to include."
)

summarize_dataset = Dataset[dict[str, Any], dict[str, Any], None](
    name="chat.summarize",
    cases=[
        Case(name="article-3-bullets", inputs={"text": ARTICLE, "maxBullets": 3}),
        Case(name="article-id", inputs={"text": ARTICLE, "maxBullets": 2, "language": "id"}),
    ],
    evaluators=[FollowsSummaryRules()],
)


def classify_task(client: httpx.AsyncClient) -> Any:
    async def run(inputs: dict[str, Any]) -> str:
        body = {"input": {"text": inputs["text"], "labels": TICKET_LABELS}}
        result = await data(await client.post("/v1/chat/tasks/classify", json=body))
        return str(result["output"]["label"])

    return run


def summarize_task(client: httpx.AsyncClient) -> Any:
    async def run(inputs: dict[str, Any]) -> dict[str, Any]:
        result = await data(await client.post("/v1/chat/tasks/summarize", json={"input": inputs}))
        output: dict[str, Any] = result["output"]
        return output

    return run
