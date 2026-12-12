"""App factory and composition root.

    uvicorn app.main:create_app --factory    (or `python -m app`)

`create_app()` builds the container from Settings, lets every enabled module
register itself, and returns the FastAPI app. Tests call it with their own
Settings and, when needed, their own module table.
"""

from collections.abc import AsyncIterator, Mapping
from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import APIRouter, Depends, FastAPI

from app.core.config import Settings
from app.core.container import Container
from app.core.health import health_router
from app.core.http.body_limit import BodyLimitMiddleware
from app.core.http.envelope import ApiErrorResponse
from app.core.http.errors import register_exception_handlers
from app.core.http.request_context import RequestContextMiddleware
from app.core.logging import configure_logging, get_logger
from app.core.metrics import start_metrics_server
from app.core.modules import ModuleContext, ModuleFactory, resolve_modules
from app.core.security import require_api_key
from app.core.telemetry import instrument_app, setup_telemetry
from app.modules import AVAILABLE_MODULES

log = get_logger(__name__)

_ERROR_RESPONSES: dict[int | str, dict[str, object]] = {
    status: {"model": ApiErrorResponse, "description": description}
    for status, description in {
        401: "Missing or invalid X-Api-Key",
        422: "Validation failed",
        500: "Internal server error",
    }.items()
}


def create_app(
    settings: Settings | None = None,
    *,
    available_modules: Mapping[str, ModuleFactory] | None = None,
) -> FastAPI:
    settings = settings or Settings()
    configure_logging(settings.log_level, json=settings.json_logs)
    telemetry = setup_telemetry(settings)

    container = Container(settings=settings)
    modules = resolve_modules(
        settings.modules, AVAILABLE_MODULES if available_modules is None else available_modules
    )
    api_router = APIRouter(
        prefix="/v1", dependencies=[Depends(require_api_key)], responses=_ERROR_RESPONSES
    )
    ctx = ModuleContext(container=container, api_router=api_router)
    for module in modules:
        module.register(ctx)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        async with AsyncExitStack() as stack:
            stack.push_async_callback(container.aclose)  # runs last, also on failed startup
            start_metrics_server(settings.metrics_port)
            for module_lifespan in ctx.lifespans:
                await stack.enter_async_context(module_lifespan())
            if not settings.api_keys:
                log.warning("api_keys_not_set", hint="/v1 is open; set API_KEYS")
            log.info(
                "startup",
                app=settings.app_name,
                version=settings.app_version,
                env=settings.app_env,
                modules=[module.name for module in modules],
            )
            yield
        log.info("shutdown")

    docs = settings.docs_enabled
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        lifespan=lifespan,
        docs_url="/docs" if docs else None,
        redoc_url=None,
        openapi_url="/openapi.json" if docs else None,
    )
    app.state.container = container
    instrument_app(app, telemetry)
    # Added last = outermost: the request id exists before the body limit answers.
    app.add_middleware(BodyLimitMiddleware, max_bytes=settings.max_request_bytes)
    app.add_middleware(RequestContextMiddleware)
    register_exception_handlers(app)
    app.include_router(health_router())
    app.include_router(api_router)
    return app
