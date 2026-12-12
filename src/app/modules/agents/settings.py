"""Agents module configuration (`AGENTS_*`). Models come from `LLM_*`."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator
from pydantic.alias_generators import to_camel
from pydantic_settings import SettingsConfigDict

from app.core.config import ModuleSettings

DEV_STATE_SECRET = "dev-only-agents-state-secret"  # noqa: S105 - refused in production


class McpServer(BaseModel):
    """A remote MCP server (Streamable HTTP) whose tools agents may use."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, frozen=True)

    #: Referenced by agent definitions; also the tool name prefix (`<name>_<tool>`).
    name: Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,31}$")]
    url: str
    #: e.g. {"Authorization": "Bearer …"}
    headers: dict[str, SecretStr] = Field(default_factory=dict)
    #: Only these tools (names without prefix); empty = all the server offers.
    allowed_tools: list[str] = Field(default_factory=list)
    #: Every call needs a human approval (see `pendingApprovals`).
    require_approval: bool = True


class AgentsSettings(ModuleSettings):
    model_config = SettingsConfigDict(
        env_prefix="AGENTS_", env_file=".env", extra="ignore", frozen=True
    )

    #: HMAC key that signs the conversation `state` handed to callers, so a
    #: forged history (fake tool results) is rejected. Required in production;
    #: rotating it invalidates states in flight.
    state_secret: SecretStr = SecretStr(DEV_STATE_SECRET)
    max_state_bytes: int = Field(default=2 * 1024 * 1024, ge=1024)
    #: Upper bound for one run (all model requests and tool calls).
    timeout_seconds: float = Field(default=120.0, gt=0)
    #: JSON list of `McpServer`, e.g. [{"name": "docs", "url": "https://mcp.example.com/mcp",
    #: "headers": {"Authorization": "Bearer x"}, "allowedTools": ["search"]}]
    mcp_servers: list[McpServer] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self) -> "AgentsSettings":
        if self.is_production and self.state_secret.get_secret_value() == DEV_STATE_SECRET:
            raise ValueError("AGENTS_STATE_SECRET is required in production")
        if len(self.state_secret.get_secret_value()) < 16:
            raise ValueError("AGENTS_STATE_SECRET must be at least 16 characters")
        names = [server.name for server in self.mcp_servers]
        if len(set(names)) != len(names):
            raise ValueError("AGENTS_MCP_SERVERS names must be unique")
        return self
