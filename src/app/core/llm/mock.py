"""`mock:*` models: deterministic, offline stand-ins for development and tests.

- Text output echoes the last user message (`[mock] <text>`), streamed word by word.
- Structured output returns schema-valid sample data (Pydantic AI's TestModel
  generator), so every task endpoint works without a provider.
"""

import json
from collections.abc import AsyncIterator

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel

_SAMPLES = TestModel()


def _last_user_text(messages: list[ModelMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, ModelRequest):
            for part in reversed(message.parts):
                if isinstance(part, UserPromptPart):
                    content = part.content
                    return content if isinstance(content, str) else json.dumps(str(content))
    return ""


def _output_call(info: AgentInfo) -> ToolCallPart | None:
    if info.output_tools and not info.allow_text_output:
        tool = info.output_tools[0]
        return ToolCallPart(tool.name, _SAMPLES.gen_tool_args(tool))
    return None


def _reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    call = _output_call(info)
    if call is not None:
        return ModelResponse(parts=[call])
    return ModelResponse(parts=[TextPart(f"[mock] {_last_user_text(messages)}")])


async def _stream(
    messages: list[ModelMessage], info: AgentInfo
) -> AsyncIterator[str | DeltaToolCalls]:
    call = _output_call(info)
    if call is not None:
        yield {0: DeltaToolCall(name=call.tool_name, json_args=call.args_as_json_str())}
        return
    words = f"[mock] {_last_user_text(messages)}".split(" ")
    for index, word in enumerate(words):
        yield word if index == len(words) - 1 else f"{word} "


def mock_model(name: str) -> FunctionModel:
    return FunctionModel(_reply, stream_function=_stream, model_name=f"mock:{name}")
