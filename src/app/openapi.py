"""`python -m app.openapi [path]`: write the OpenAPI contract (default `openapi.json`).

Built with every available module enabled, so the snapshot is the full API
regardless of the local MODULES. CI fails when the committed file is stale;
callers (nest-boilerplate, next-boilerplate) generate their types from it.
"""

import json
import sys
from pathlib import Path

from app.core.config import Settings
from app.main import create_app
from app.modules import AVAILABLE_MODULES


def export(path: Path) -> None:
    settings = Settings(
        _env_file=None,
        app_env="test",
        app_version="contract",
        api_docs=True,
        log_level="WARNING",
        modules=list(AVAILABLE_MODULES),
    )
    schema = create_app(settings).openapi()
    path.write_text(json.dumps(schema, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    export(Path(sys.argv[1] if len(sys.argv) > 1 else "openapi.json"))
