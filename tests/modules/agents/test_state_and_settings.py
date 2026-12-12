import pytest
from pydantic import ValidationError
from pydantic_ai import ApprovalRequiredToolset, PrefixedToolset

from app.modules.agents.application.definitions import AgentDefinition
from app.modules.agents.application.state import StateCodec
from app.modules.agents.infrastructure.tools import ToolCatalog, _mcp_toolset
from app.modules.agents.settings import AgentsSettings, McpServer
from app.shared.application.cqrs import CommandBus, QueryBus
from app.shared.domain.errors import DomainError

CODEC = StateCodec("a-secret-of-16-chars", max_bytes=10_000)


def test_state_round_trip_is_bound_to_the_agent() -> None:
    history = b'[{"kind": "request"}]' * 10
    state = CODEC.encode("assistant", history)
    assert CODEC.decode("assistant", state) == history
    with pytest.raises(DomainError, match="not issued for this agent"):
        CODEC.decode("other", state)
    with pytest.raises(DomainError, match="not issued"):
        StateCodec("another-secret-16chars", max_bytes=10_000).decode("assistant", state)


@pytest.mark.parametrize("state", ["", "@@@", "AAAA", "x" * 20_000])
def test_malformed_states(state: str) -> None:
    with pytest.raises(DomainError) as error:
        CODEC.decode("assistant", state)
    assert error.value.code == "AGENT_STATE_INVALID"


def test_decompression_is_bounded() -> None:
    bomb = CODEC.encode("assistant", b"0" * 50_000)  # compresses to a tiny token
    with pytest.raises(DomainError, match="too large"):
        CODEC.decode("assistant", bomb)


def test_production_needs_a_state_secret() -> None:
    with pytest.raises(ValidationError, match="AGENTS_STATE_SECRET is required"):
        AgentsSettings(_env_file=None, APP_ENV="production")


def test_mcp_servers_from_env_json(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "AGENTS_MCP_SERVERS",
        '[{"name": "docs", "url": "https://mcp.example.com/mcp", '
        '"headers": {"Authorization": "Bearer x"}, "allowedTools": ["search"], '
        '"requireApproval": false}]',
    )
    server = AgentsSettings(_env_file=None).mcp_servers[0]
    assert server.name == "docs"
    assert server.headers["Authorization"].get_secret_value() == "Bearer x"
    assert server.allowed_tools == ["search"]
    assert server.require_approval is False


def test_mcp_toolsets_are_prefixed_and_gated_by_approval() -> None:
    gated = _mcp_toolset(McpServer(name="docs", url="https://mcp.example.com/mcp"))
    assert isinstance(gated, ApprovalRequiredToolset)
    assert isinstance(gated.wrapped, PrefixedToolset)
    open_ = _mcp_toolset(McpServer(name="docs", url="https://x/mcp", require_approval=False))
    assert isinstance(open_, PrefixedToolset)


@pytest.mark.parametrize(
    ("tools", "message"),
    [(("teleport",), "unknown tool 'teleport'"), (("mcp:github",), "unknown MCP server 'github'")],
)
def test_agent_definitions_are_validated_at_startup(tools: tuple[str, ...], message: str) -> None:
    catalog = ToolCatalog(QueryBus(), CommandBus(), [])
    with pytest.raises(ValueError, match=message):
        catalog.validate(AgentDefinition(name="a", description="", prompt="assistant", tools=tools))
