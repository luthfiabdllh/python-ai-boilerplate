"""Typed configuration from environment variables (and `.env` in development).

- `Settings` holds app-wide values. Read it through the container
  (`container.settings`) or `SettingsDep`, never through `os.environ`.
- Each module declares its own `ModuleSettings` subclass with an env prefix
  (e.g. `RAG_`), so a module carries its configuration with it when it is
  extracted. Every variable is listed in `.env.example`.
- Production refuses to start on unsafe values (`_production_guards`).
"""

from typing import Annotated, Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

type AppEnv = Literal["development", "test", "production"]


def split_csv(value: object) -> object:
    """`"a, b,,c"` → `["a", "b", "c"]` for comma-separated env lists."""
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return value


class _BaseSettings(BaseSettings):
    # env_ignore_empty: `FOO=` in .env means "not set" (use the default), not "".
    model_config = SettingsConfigDict(
        env_file=".env", extra="ignore", frozen=True, env_ignore_empty=True
    )

    app_env: AppEnv = "development"

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"


class Settings(_BaseSettings):
    # ── App ──────────────────────────────────────────────────────────────────
    app_name: str = "python-ai-boilerplate"
    #: Set by the release build; reported on /health/live.
    app_version: str = "0.0.0-dev"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    #: `console` (coloured, development) or `json` (everything else). Empty = by APP_ENV.
    log_format: Literal["console", "json"] | None = None
    host: str = "0.0.0.0"  # noqa: S104 - the container is the network boundary
    port: int = Field(default=8000, ge=1, le=65535)
    #: Swagger UI + /openapi.json. Empty = on everywhere except production.
    api_docs: bool | None = None
    #: Largest request body accepted (413 above). Keep it >= the biggest upload
    #: a module allows (e.g. INFERENCE_MAX_IMAGE_BYTES).
    max_request_bytes: int = Field(default=10 * 1024 * 1024 + 64 * 1024, ge=1024)

    # ── Observability (extra `observability`; each part is off until configured) ─
    #: OTLP/HTTP collector, e.g. http://otel-collector:4318. Empty = no OTel export.
    otel_exporter_otlp_endpoint: str | None = None
    #: Service name in traces. Empty = APP_NAME.
    otel_service_name: str | None = None
    #: Put prompts, answers and tool arguments in LLM spans (may contain personal data).
    otel_include_llm_content: bool = False
    #: Sends traces to Pydantic Logfire (plus OTLP when its endpoint is set too).
    logfire_token: SecretStr | None = None
    sentry_dsn: SecretStr | None = None
    #: 0 = errors only; 0.1 = also 10 % of requests as performance traces.
    sentry_traces_sample_rate: float = Field(default=0.0, ge=0, le=1)
    #: Prometheus `/metrics` on its own port (keep it internal). 0 = disabled.
    metrics_port: int = Field(default=9464, ge=0, le=65535)

    # ── Modules ──────────────────────────────────────────────────────────────
    #: Enabled modules, comma-separated (see `app.modules.AVAILABLE_MODULES`).
    modules: Annotated[list[str], NoDecode] = Field(default_factory=list)

    # ── Service-to-service auth ──────────────────────────────────────────────
    #: Keys accepted in `X-Api-Key` on /v1/*, comma-separated (rotate without
    #: downtime). Empty = open, allowed only outside production.
    api_keys: Annotated[list[SecretStr], NoDecode] = Field(default_factory=list)

    @field_validator("modules", "api_keys", mode="before")
    @classmethod
    def _csv(cls, value: object) -> object:
        return split_csv(value)

    @field_validator("modules")
    @classmethod
    def _unique_modules(cls, value: list[str]) -> list[str]:
        return list(dict.fromkeys(name.lower() for name in value))

    @model_validator(mode="after")
    def _production_guards(self) -> "Settings":
        if self.is_production and not self.api_keys:
            raise ValueError("API_KEYS is required in production")
        return self

    @property
    def docs_enabled(self) -> bool:
        return self.api_docs if self.api_docs is not None else not self.is_production

    @property
    def json_logs(self) -> bool:
        return (
            self.log_format or ("console" if self.app_env == "development" else "json")
        ) == "json"


class ModuleSettings(_BaseSettings):
    """Base for a module's own settings: subclass with `env_prefix="<MODULE>_"`.

    `APP_ENV` is read too (no prefix), so modules can add production guards.
    """

    app_env: AppEnv = Field(default="development", validation_alias="APP_ENV")
