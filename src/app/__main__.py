"""`python -m app [--reload]`: run the API with uvicorn, configured from Settings."""

import sys

import uvicorn

from app.core.config import Settings


def main() -> None:
    settings = Settings()
    reload = "--reload" in sys.argv[1:]
    uvicorn.run(
        "app.main:create_app",
        factory=True,
        host=settings.host,
        port=settings.port,
        log_config=None,  # logging is configured by create_app (structlog)
        access_log=False,  # RequestContextMiddleware logs requests
        proxy_headers=True,
        server_header=False,
        reload=reload,
        reload_dirs=["src"] if reload else None,
    )


if __name__ == "__main__":
    main()
