import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI
from pydantic import SecretStr
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel

from app.core.llm.catalog import LlmCatalog
from app.core.llm.settings import LlmSettings
from app.core.modules import ModuleFactory
from app.modules.agents.application.definitions import AgentDefinition
from app.modules.agents.module import AgentsModule
from app.modules.agents.settings import AgentsSettings
from app.modules.inference.module import InferenceModule
from app.modules.inference.settings import InferenceSettings
from tests.conftest import make_settings, running_app
from tests.modules.rag.conftest import rag_module

SECRET = SecretStr("test-secret-at-least-16")


def llm(model: Model | None = None) -> LlmCatalog:
    return LlmCatalog(
        LlmSettings(_env_file=None, models={"default": "mock:echo", "fast": "mock:fast"}),
        overrides={"default": model} if model else None,
    )


@asynccontextmanager
async def agents_app(
    model: Model | None = None,
    *,
    with_rag: bool = False,
    with_inference: bool = False,
    agents: list[AgentDefinition] | None = None,
    **settings: Any,
) -> AsyncIterator[tuple[FastAPI, httpx.AsyncClient]]:
    catalog = llm(model)
    modules: dict[str, ModuleFactory] = {
        "agents": lambda: AgentsModule(
            AgentsSettings(_env_file=None, state_secret=SECRET, **settings),
            llm=catalog,
            agents=agents,
        )
    }
    if with_rag:
        rag = rag_module()
        modules["rag"] = lambda: rag
    if with_inference:
        inference = InferenceModule(InferenceSettings(_env_file=None))
        modules["inference"] = lambda: inference
    async with running_app(make_settings(modules=list(modules)), modules) as app:
        yield app


def tool_then_answer(
    tool: str, args: dict[str, Any], answer: str = "Done", *, seen_tools: list[str] | None = None
) -> FunctionModel:
    """Calls `tool` once, then answers `<answer>: <tool result>`.
    `seen_tools` receives the names of the tools offered to the model."""

    def tool_result(messages: list[ModelMessage]) -> str | None:
        last = messages[-1]
        parts = last.parts if isinstance(last, ModelRequest) else []
        returns = [p for p in parts if isinstance(p, ToolReturnPart)]
        return returns[-1].model_response_str() if returns else None

    def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if seen_tools is not None:
            seen_tools[:] = [t.name for t in info.function_tools]
        result = tool_result(messages)
        if result is not None:
            return ModelResponse(parts=[TextPart(f"{answer}: {result}")])
        return ModelResponse(parts=[ToolCallPart(tool, args, tool_call_id="call-1")])

    async def stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        result = tool_result(messages)
        if result is not None:
            yield f"{answer}: "
            yield result
            return
        yield {0: DeltaToolCall(name=tool, json_args=json.dumps(args), tool_call_id="call-1")}

    return FunctionModel(script, stream_function=stream)


def body(message: str | None = None, **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {"context": {"namespace": "acme"}, **extra}
    if message is not None:
        payload["message"] = message
    return payload
