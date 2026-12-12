"""Health checks — same contract as nest-boilerplate (terminus shape):

- `GET /health/live`  — the process is up (no dependency checked) + APP_VERSION.
- `GET /health/ready` — every registered check is up; 503 otherwise.
  `{ status: "ok"|"error", info: {...}, error: {...}, details: {...} }`

Modules register their own checks (`ModuleContext.add_health_check`), so a
disabled module is not checked. Not versioned, not enveloped, no API key.
"""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.core.logging import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class HealthStatus:
    up: bool
    details: dict[str, Any] = field(default_factory=dict)


type HealthCheck = Callable[[], Awaitable[HealthStatus]]


class HealthRegistry:
    def __init__(self, timeout_seconds: float = 3.0) -> None:
        self._checks: dict[str, HealthCheck] = {}
        self._timeout = timeout_seconds

    def add(self, name: str, check: HealthCheck) -> None:
        if name in self._checks:
            raise ValueError(f"Health check '{name}' is already registered")
        self._checks[name] = check

    @property
    def names(self) -> list[str]:
        return list(self._checks)

    async def run(self) -> tuple[bool, dict[str, Any]]:
        names = list(self._checks)
        results = await asyncio.gather(*(self._run_one(name) for name in names))
        details = {
            name: {"status": "up" if r.up else "down", **r.details}
            for name, r in zip(names, results, strict=True)
        }
        healthy = all(r.up for r in results)
        payload = {
            "status": "ok" if healthy else "error",
            "info": {k: v for k, v in details.items() if v["status"] == "up"},
            "error": {k: v for k, v in details.items() if v["status"] != "up"},
            "details": details,
        }
        return healthy, payload

    async def _run_one(self, name: str) -> HealthStatus:
        try:
            return await asyncio.wait_for(self._checks[name](), timeout=self._timeout)
        except TimeoutError:
            return HealthStatus(
                up=False, details={"message": f"timed out after {self._timeout:g}s"}
            )
        except Exception as exc:
            log.warning("health_check_failed", check=name, error=type(exc).__name__)
            return HealthStatus(up=False, details={"message": type(exc).__name__})


def health_router() -> APIRouter:
    router = APIRouter(prefix="/health", tags=["health"], include_in_schema=False)

    @router.get("/live")
    async def live(request: Request) -> dict[str, str]:
        return {"status": "ok", "version": request.app.state.container.settings.app_version}

    @router.get("/ready")
    async def ready(request: Request) -> JSONResponse:
        healthy, payload = await request.app.state.container.health.run()
        return JSONResponse(status_code=200 if healthy else 503, content=payload)

    return router
