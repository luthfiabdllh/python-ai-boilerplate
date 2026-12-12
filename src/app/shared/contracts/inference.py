"""Contracts of the `inference` module: what other modules may use.

JSON predictors only (image predictors need an upload). Inputs and outputs
are plain JSON-shaped dicts, validated by the predictor's own schema. Check
`query_bus.handles(DescribePredictors)` first: the module may be disabled.
"""

from dataclasses import dataclass
from typing import Any

from app.shared.application.cqrs import Command, Query


@dataclass(frozen=True)
class PredictorDescription:
    name: str
    task: str
    description: str
    #: JSON Schema of the input (camelCase properties, as on the HTTP API).
    input_schema: dict[str, Any]
    loaded: bool


@dataclass(frozen=True)
class DescribePredictors(Query[list[PredictorDescription]]):
    """The JSON predictors, with their input schema."""


@dataclass(frozen=True)
class PredictorResult:
    predictor: str
    model: str
    version: str
    output: dict[str, Any]


@dataclass(frozen=True)
class RunPredictor(Command[PredictorResult]):
    predictor: str
    input: dict[str, Any]
