import subprocess
import sys

SCRIPT = """
import sys
from app.core.config import Settings
from app.main import create_app
create_app(Settings(_env_file=None, app_env="test", modules=[], log_level="ERROR"))
heavy = [
    "pydantic_ai", "sqlalchemy", "asyncpg", "pgvector", "onnxruntime", "boto3", "fastmcp", "PIL",
    "app.modules.chat", "app.modules.rag", "app.modules.inference", "app.modules.agents",
]
print(*[name for name in heavy if name in sys.modules])
"""


def test_disabled_modules_and_their_dependencies_are_not_imported() -> None:
    # A fresh interpreter: the test process itself has imported everything.
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", SCRIPT], capture_output=True, text=True, check=True
    )
    assert result.stdout.split() == []
