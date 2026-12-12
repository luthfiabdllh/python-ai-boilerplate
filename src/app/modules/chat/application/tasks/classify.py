from typing import Literal, cast

from pydantic import Field, create_model

from app.modules.chat.application.tasks.base import ChatTask, TaskModel
from app.shared.domain.errors import DomainError
from app.shared.errors import ErrorCode


class ClassifyInput(TaskModel):
    text: str = Field(min_length=1, max_length=20_000, description="Text to classify.")
    labels: list[str] = Field(min_length=2, max_length=50, description="Allowed labels.")
    instructions: str | None = Field(
        default=None, max_length=2_000, description="Optional guidance on what each label means."
    )


class ClassifyOutput(TaskModel):
    label: str = Field(description="Exactly one of the offered labels.")
    confidence: float = Field(ge=0, le=1, description="0..1, how sure the model is.")
    reason: str = Field(description="One sentence explaining the choice.")


def _output_for(task_input: ClassifyInput) -> type[ClassifyOutput]:
    # The schema sent to the model allows only the offered labels.
    labels = Literal[tuple(dict.fromkeys(task_input.labels))]  # type: ignore[valid-type]
    model = create_model(
        "ClassifyOutput",
        __base__=ClassifyOutput,
        label=(labels, Field(description="Exactly one of the offered labels.")),  # type: ignore[arg-type]
    )
    return cast(type[ClassifyOutput], model)


def _check(task_input: ClassifyInput, output: ClassifyOutput) -> None:
    if output.label not in task_input.labels:  # providers that ignore enum constraints
        raise DomainError(
            "unavailable",
            ErrorCode.CHAT_TASK_OUTPUT_INVALID,
            "The model chose a label that was not offered.",
            {"label": output.label},
        )


CLASSIFY = ChatTask(
    name="classify",
    version="1",
    description="Picks exactly one of the given labels for a text, with confidence and reason.",
    input_type=ClassifyInput,
    output_type=ClassifyOutput,
    output_type_for=_output_for,
    check_output=_check,
)
