"""Shared LLM access (Pydantic AI) for modules' infrastructure layers.

Only `infrastructure/` code may import this package: domain and application
layers talk to models through their own ports.
"""

import os

# Pydantic AI prints a banner and checks PyPI for updates once a day; neither
# belongs in a service (stdout noise, outbound calls). Set before any import.
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
os.environ.setdefault("PYDANTIC_AI_NO_VERSION_CHECK", "1")
