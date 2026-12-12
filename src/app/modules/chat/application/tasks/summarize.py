from pydantic import Field

from app.modules.chat.application.tasks.base import ChatTask, TaskModel


class SummarizeInput(TaskModel):
    text: str = Field(min_length=1, max_length=100_000, description="Text to summarize.")
    max_bullets: int = Field(default=5, ge=1, le=10)
    language: str | None = Field(
        default=None, description="Answer language (e.g. `id`, `en`). Empty = the text's language."
    )


class SummarizeOutput(TaskModel):
    title: str = Field(description="A short title, at most 10 words.")
    summary: str = Field(description="One paragraph summary.")
    bullets: list[str] = Field(description="Key points, most important first.")


SUMMARIZE = ChatTask(
    name="summarize",
    version="1",
    description="Title, one-paragraph summary and key points of a text.",
    input_type=SummarizeInput,
    output_type=SummarizeOutput,
)
