"""Structured-output tasks: a versioned prompt + typed input and output.

Each task becomes `POST /v1/chat/tasks/<name>` with its own request/response
schema in OpenAPI. To add one: create `tasks/<name>.py` with a `ChatTask`,
its prompt in `prompts/tasks/<name>.md`, and add it to `tasks.TASKS`.
Bump `version` whenever the prompt or schema changes meaningfully, so
callers and evals can tell answers from different versions apart.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel

from app.modules.chat.application.prompts import load_prompt


class TaskModel(BaseModel):
    """Base for task inputs/outputs: camelCase on the wire like every other
    schema, snake_case towards the model (prompts name fields that way)."""

    model_config = ConfigDict(
        alias_generator=to_camel, populate_by_name=True, serialize_by_alias=True
    )


def _no_check[I, O](_input: I, _output: O) -> None:
    return None


@dataclass(frozen=True)
class ChatTask[I: TaskModel, O: TaskModel]:
    name: str
    version: str
    description: str
    input_type: type[I]
    output_type: type[O]
    #: Narrows the output schema for one input (e.g. an enum of the offered
    #: labels), so the model is constrained instead of corrected afterwards.
    output_type_for: Callable[[I], type[O]] | None = None
    #: Business rules the schema cannot express; raise DomainError to reject.
    check_output: Callable[[I, O], None] = field(default=_no_check)

    @property
    def instructions(self) -> str:
        return load_prompt(f"tasks/{self.name}")

    def render(self, task_input: I) -> str:
        """The user prompt: the task input as JSON (field names as in the schema)."""
        return task_input.model_dump_json(indent=2, by_alias=False)

    def output_type_of(self, task_input: I) -> type[O]:
        return self.output_type_for(task_input) if self.output_type_for else self.output_type
