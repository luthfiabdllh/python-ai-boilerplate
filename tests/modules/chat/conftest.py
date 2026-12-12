from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI
from pydantic_ai.models import Model

from app.core.llm.catalog import LlmCatalog
from app.core.llm.settings import LlmSettings
from app.modules.chat.module import ChatModule
from app.modules.chat.settings import ChatSettings
from tests.conftest import make_settings, running_app


def llm_settings(**overrides: Any) -> LlmSettings:
    values: dict[str, Any] = {"models": "default=mock:echo,fast=mock:fast", **overrides}
    return LlmSettings(_env_file=None, **values)


@asynccontextmanager
async def chat_app(
    *, model: Model | None = None, **chat_settings: Any
) -> AsyncIterator[tuple[FastAPI, httpx.AsyncClient]]:
    """The app with only the chat module; `model` replaces the `default` alias."""
    catalog = LlmCatalog(llm_settings(), overrides={"default": model} if model else None)
    module = ChatModule(ChatSettings(_env_file=None, **chat_settings), catalog)
    async with running_app(make_settings(modules=["chat"]), {"chat": lambda: module}) as app:
        yield app


def user(content: str) -> dict[str, str]:
    return {"role": "user", "content": content}


def assistant(content: str) -> dict[str, str]:
    return {"role": "assistant", "content": content}


def parse_sse(body: str) -> list[tuple[str, str]]:
    """`event: x\\ndata: y\\n\\n…` → [(x, y), …] (keep-alive comments ignored)."""
    events = []
    for block in body.strip().split("\n\n"):
        fields = dict(
            line.split(": ", 1) for line in block.splitlines() if line and not line.startswith(":")
        )
        if fields:
            events.append((fields.get("event", "message"), fields.get("data", "")))
    return events
