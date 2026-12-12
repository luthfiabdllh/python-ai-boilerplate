"""RAG answers: is the right document cited, and does the service refuse
questions the knowledge base cannot answer (instead of inventing)?

Replace CORPUS and the cases with a sample of your own documents/questions.
"""

from dataclasses import dataclass
from typing import Any

import httpx
from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import Evaluator, EvaluatorContext

from evals.harness import data

NAMESPACE = "evals"

CORPUS = {
    "policies/refunds.md": (
        "Refund policy",
        "# Refunds\n\nCustomers can request a refund within 30 days of purchase. "
        "Approved refunds are paid back to the original payment method within 14 days.",
    ),
    "policies/shipping.md": (
        "Shipping",
        "# Shipping\n\nOrders ship from the Jakarta warehouse within two business days. "
        "Delivery to Bali takes three to five days.",
    ),
    "hr/leave.md": (
        "Leave policy",
        "# Annual leave\n\nEmployees get 15 days of paid annual leave per year. "
        "Unused days can be carried over until March of the following year.",
    ),
}


@dataclass(frozen=True)
class Expected:
    source: str | None  # None: the answer must be "not found"


rag_dataset = Dataset[str, dict[str, Any], Expected](
    name="rag.answer",
    cases=[
        Case(
            name="refund-window",
            inputs="How long do I have to ask for a refund?",
            metadata=Expected("policies/refunds.md"),
        ),
        Case(
            name="refund-speed",
            inputs="Berapa lama dana refund kembali?",
            metadata=Expected("policies/refunds.md"),
        ),
        Case(
            name="bali-delivery",
            inputs="How many days does delivery to Bali take?",
            metadata=Expected("policies/shipping.md"),
        ),
        Case(
            name="carry-over",
            inputs="Can I carry unused leave days into next year?",
            metadata=Expected("hr/leave.md"),
        ),
        Case(
            name="out-of-scope", inputs="What is the capital of Australia?", metadata=Expected(None)
        ),
        Case(
            name="out-of-scope-id",
            inputs="Siapa pemenang piala dunia 2010?",
            metadata=Expected(None),
        ),
    ],
)


@dataclass
class AnswersFromTheRightSource(Evaluator[str, dict[str, Any], Expected]):
    def evaluate(self, ctx: EvaluatorContext[str, dict[str, Any], Expected]) -> dict[str, bool]:
        expected = ctx.metadata.source if ctx.metadata else None
        cited = {c["externalId"] for c in ctx.output["citations"]}
        if expected is None:
            return {"refuses_out_of_scope": not ctx.output["grounded"] or not cited}
        return {
            "grounded": bool(ctx.output["grounded"]),
            "cites_expected_source": expected in cited,
        }


rag_dataset.add_evaluator(AnswersFromTheRightSource())


async def ingest_corpus(client: httpx.AsyncClient) -> None:
    for external_id, (title, content) in CORPUS.items():
        body = {
            "namespace": NAMESPACE,
            "externalId": external_id,
            "title": title,
            "content": content,
        }
        await data(await client.post("/v1/rag/documents", json=body))


def rag_task(client: httpx.AsyncClient) -> Any:
    async def run(question: str) -> dict[str, Any]:
        body = {"namespace": NAMESPACE, "question": question, "topK": 3}
        answer: dict[str, Any] = await data(await client.post("/v1/rag/answer", json=body))
        return answer

    return run
