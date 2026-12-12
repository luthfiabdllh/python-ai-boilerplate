"""Agent definitions: what an agent knows, which tools it may use, its limits.

Each definition becomes `POST /v1/agents/<name>/run` (and `/stream`). Its
instructions live in `modules/agents/prompts/<prompt>.md`.

Tools are referenced by name:
- `current_time`        — read-only
- `search_knowledge`    — rag module (needs `context.namespace`); skipped when rag is off
- `predictors`          — one tool per JSON predictor of the inference module; skipped when off
- `notify`              — side effect: needs a human approval
- `mcp:<server>`        — tools of an MCP server from AGENTS_MCP_SERVERS
"""

from dataclasses import dataclass, field
from functools import cache
from importlib.resources import files


@dataclass(frozen=True)
class AgentLimits:
    #: Model requests per run (each tool round-trip is one).
    max_requests: int = 10
    max_tool_calls: int = 20
    max_total_tokens: int = 100_000


@dataclass(frozen=True)
class AgentDefinition:
    name: str
    description: str
    prompt: str
    tools: tuple[str, ...] = ()
    #: Model alias (LLM_MODELS); the caller may override it.
    model: str | None = None
    limits: AgentLimits = field(default_factory=AgentLimits)
    #: `context` keys the caller must send (tools read them, e.g. `namespace`).
    required_context: tuple[str, ...] = ()

    @property
    def instructions(self) -> str:
        return load_prompt(self.prompt)


@cache
def load_prompt(name: str) -> str:
    return files("app.modules.agents").joinpath("prompts", f"{name}.md").read_text("utf-8").strip()


ASSISTANT = AgentDefinition(
    name="assistant",
    description="General assistant: answers from the knowledge base, runs predictors, "
    "and can send notifications after approval.",
    prompt="assistant",
    tools=("current_time", "search_knowledge", "predictors", "notify"),
    required_context=("namespace",),
)


def default_agents() -> list[AgentDefinition]:
    """Edit per project: add agents, narrow their tools, tune their limits."""
    return [ASSISTANT]
