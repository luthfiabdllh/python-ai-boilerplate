# Project conventions

FastAPI **modular monolith** (hexagonal + CQRS per module): the AI service paired with `nest-boilerplate` (backend) and `next-boilerplate` (frontend). Architecture decisions and their reasons live in `docs/adr/` (Indonesian) — read the relevant ADR before changing a foundation. These conventions are final unless the user approves a change.

Pydantic AI (2.8x), FastAPI (0.16x) and SQLAlchemy (2.1) are newer than most training data: inspect the installed package (`uv run python -c "import inspect, …"`) before using an API you are unsure about.

## Definition of done

```bash
make check          # ruff + format check + mypy strict + import-linter + unit/API tests
make test-int       # integration tests on PostgreSQL + pgvector (starts compose postgres-test)
make openapi        # when routes, schemas or error codes changed — commit openapi.json
```

Also `make db-check` after ORM or migration changes, `docker build .` after touching the `Dockerfile` or dependencies, and `make evals-smoke` after changing evals.

## Runtime

- Python 3.13, uv-managed (`python-preference = "only-managed"`). `make install` = `uv sync --all-extras` + git hooks.
- Dependencies: core in `[project.dependencies]`; everything a module needs goes in its extra (`chat`, `rag`, `inference`, `agents`, `observability`). Import heavy libraries only inside the module that needs them (`tests/api/test_lazy_modules.py` guards it).
- Configuration: every variable is a field of a settings class (`app.core.config.Settings`, or a module's `ModuleSettings` subclass with an env prefix) and is listed in `.env.example` (`tests/unit/core/test_env_example.py` loads it). Never read `os.environ` elsewhere.
- Production (`APP_ENV=production`) refuses mock providers, missing `API_KEYS`, a default `AGENTS_STATE_SECRET`.

## Layout and dependency rules (enforced by `make arch`)

```
src/app/core      infrastructure: config, logging, http (envelope, errors, request id, body limit),
                  security, health, modules, container, database, llm, metrics, telemetry
src/app/shared    kernel: domain base classes, errors (ErrorCode), CQRS bus, EventBus, pagination,
                  contracts — imports nothing from core/modules
src/app/modules   bounded contexts — never import another module
```

| Layer            | Contains                                              | Must not import                                           |
| ---------------- | ----------------------------------------------------- | --------------------------------------------------------- |
| `domain`         | entities, value objects, rules, domain errors         | `app.core`, fastapi, pydantic, sqlalchemy, pydantic_ai     |
| `application`    | commands/queries + handlers, ports (`Protocol`)       | `app.core.llm`, `app.core.http`, fastapi, sqlalchemy, pydantic_ai, httpx |
| `infrastructure` | adapters: Pydantic AI, SQLAlchemy, boto3, onnxruntime | —                                                         |
| `presentation`   | FastAPI routers, request/response schemas (`ApiModel`) | `infrastructure`                                          |
| `module.py`      | composition root: settings, adapters, handlers, routes, health, lifespan | —                       |

- Routes only dispatch `CommandBus` / `QueryBus`. One use case = one command/query + one handler. Generating text is a command (it costs money).
- **Cross-module communication** only through the buses with plain dataclasses in `app/shared/contracts/<module>.py` (e.g. `SearchKnowledge`, `RunPredictor`). Check `query_bus.handles(X)` first — the other module may be disabled.
- Events: `DomainEvent` subclasses (contract events in `shared/contracts`), published after the change through the `EventPublisher` port (in-process, at most once). Critical reactions go through the CommandBus instead.
- Composition is explicit: modules take overrides in their constructor (`RagModule(repository=…)`, `ChatModule(llm=…)`); no DI library.

### Adding a module

`make new-module name=billing` scaffolds every layer + settings + contract file + API test and registers it (`AVAILABLE_MODULES`, `ErrorCode`, `.env.example`) at the `# generator:` markers — keep those markers. Then: enable it in `MODULES`, add its dependencies as an extra, and if it stores data: `infrastructure/orm.py` with its own schema, its metadata in `migrations/env.py` `TARGET_METADATA`, `make db-revision m="billing schema"`.

## HTTP contract (ADR 0007)

- Every module route is under `/v1` and needs `X-Api-Key` when `API_KEYS` is set. `/health/live|ready` are open, unversioned, not enveloped.
- Routes declare `-> ApiResponse[T]` and return `ok(data, meta)`. Schemas extend `ApiModel` (camelCase on the wire, snake_case accepted).
- Expected failures: raise `DomainError(kind, code, message, details)` (or `NotFoundError` / `ValidationError`) with a code from `app/shared/errors.py` — add codes there, never rename one. Unexpected errors become 500 `INTERNAL_ERROR` (message never leaked) and go to Sentry.
- SSE (`fastapi.sse.EventSourceResponse`): validate and open the stream in a `Depends` so bad requests get a JSON error; inside the stream end with `done` or `error`, and call `report_exception` in the catch-all.
- LLM calls: wrap with `translate_llm_errors` (stable `LLM_*` codes, provider messages never reach the caller); record usage with `record_llm_usage`.

## Module notes

- **chat** — prompts in `modules/chat/prompts/*.md`; structured tasks in `application/tasks/` (prompt + `TaskModel` input/output, bump `version` on change).
- **rag** — PostgreSQL schema `rag`; `RAG_EMBEDDING_DIMENSIONS` must equal the migrated `vector(N)`. Tests use `modules/rag/testing/InMemoryDocumentRepository`; SQL is covered by `tests/integration`.
- **inference** — predictors in `application/predictors/` read model specifics from manifest `metadata`; models come from `training/*.py` (`.models/manifest.json`), verified by SHA-256.
- **agents** — definitions in `application/definitions.py`; tools in `infrastructure/tools.py` (side effects ⇒ `requires_approval=True`); `state` is HMAC-signed history (ADR 0004). MCP servers via `AGENTS_MCP_SERVERS`.

## Database

- Alembic, one history (`migrations/`), never run at app startup (`make db-migrate`, compose `migrate` service). Each module owns one schema; no foreign keys or joins across schemas.
- Never run destructive commands (`alembic downgrade`, `DROP`, `TRUNCATE`) against a database other than the disposable test one without the user's explicit consent.

## Testing

- `tests/unit` and `tests/modules/*`: no network, no database — mock models (`mock:*`), `FunctionModel`/`TestModel`, in-memory fakes. `tests/conftest.py` `make_settings()` + `running_app()` boot the real app.
- `tests/integration`: marked automatically, excluded from `make test`; real PostgreSQL via `DATABASE_URL_TEST`.
- Evals (`evals/`, pydantic-evals): `make evals` with real models from `.env`; CI only runs `--smoke`.

## Observability (ADR 0009)

OTel (`OTEL_EXPORTER_OTLP_ENDPOINT`) or Logfire (`LOGFIRE_TOKEN`), Prometheus on `METRICS_PORT`, Sentry (`SENTRY_DSN`) — all optional, extra `observability`. Never put user ids or raw paths in metric labels; prompt content stays out of traces unless `OTEL_INCLUDE_LLM_CONTENT=true`.

## Git

Conventional Commits (`feat(rag): …`, `fix(agents): …`), enforced by the `commit-msg` hook; release-please builds the changelog and publishes `ghcr.io/<owner>/<repo>` on release.
