"""Registered structured-output tasks (one route each: POST /v1/chat/tasks/<name>)."""

from typing import Any

from app.modules.chat.application.tasks.base import ChatTask
from app.modules.chat.application.tasks.classify import CLASSIFY
from app.modules.chat.application.tasks.summarize import SUMMARIZE

TASKS: dict[str, ChatTask[Any, Any]] = {task.name: task for task in (SUMMARIZE, CLASSIFY)}

__all__ = ["TASKS", "ChatTask"]
