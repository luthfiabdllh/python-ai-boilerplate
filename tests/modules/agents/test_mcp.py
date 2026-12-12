"""MCP end to end: a real FastMCP server over Streamable HTTP on localhost."""

import socket
import threading
import time
from collections.abc import Iterator

import pytest
import uvicorn
from fastmcp import FastMCP

from app.modules.agents.application.definitions import AgentDefinition
from tests.modules.agents.conftest import agents_app, body, tool_then_answer

pytestmark = pytest.mark.anyio

server = FastMCP("docs")


@server.tool
def lookup(term: str) -> str:
    """Looks up a term in the glossary."""
    return f"{term}: a term from the MCP glossary"


@server.tool
def delete_everything() -> str:
    """Not allowed for agents (filtered out by allowedTools)."""
    return "boom"


@pytest.fixture(scope="module")
def mcp_url() -> Iterator[str]:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    config = uvicorn.Config(server.http_app(path="/mcp"), port=port, log_level="error")
    instance = uvicorn.Server(config)
    thread = threading.Thread(target=instance.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not instance.started and time.monotonic() < deadline:
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}/mcp"
    instance.should_exit = True
    thread.join(5)


DOCS_AGENT = AgentDefinition(name="docs", description="", prompt="assistant", tools=("mcp:docs",))


async def test_agent_uses_allowed_mcp_tools(mcp_url: str) -> None:
    seen: list[str] = []
    model = tool_then_answer("docs_lookup", {"term": "RRF"}, "MCP said", seen_tools=seen)

    servers = [
        {"name": "docs", "url": mcp_url, "allowedTools": ["lookup"], "requireApproval": False}
    ]
    async with agents_app(model, agents=[DOCS_AGENT], mcp_servers=servers) as (
        _a,
        c,
    ):
        data = (await c.post("/v1/agents/docs/run", json=body("what is RRF?"))).json()["data"]

    assert seen == ["docs_lookup"]  # prefixed; delete_everything filtered out
    assert data["output"] == "MCP said: RRF: a term from the MCP glossary"


async def test_mcp_tools_need_approval_by_default(mcp_url: str) -> None:
    servers = [{"name": "docs", "url": mcp_url}]
    model = tool_then_answer("docs_lookup", {"term": "RRF"})
    async with agents_app(model, agents=[DOCS_AGENT], mcp_servers=servers) as (_a, c):
        data = (await c.post("/v1/agents/docs/run", json=body("what is RRF?"))).json()["data"]
    assert data["status"] == "awaiting_approval"
    assert data["pendingApprovals"][0]["tool"] == "docs_lookup"
