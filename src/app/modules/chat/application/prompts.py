"""Versioned prompts shipped with the module (`modules/chat/prompts/*.md`).

Prompts live next to the code that uses them, are reviewed like code and
travel with the module when it is extracted. Edit `prompts/system.md` to give
a project its assistant persona.
"""

from functools import cache
from importlib.resources import files


@cache
def load_prompt(name: str) -> str:
    """`load_prompt("tasks/summarize")` → the stripped content of `prompts/tasks/summarize.md`."""
    resource = files("app.modules.chat").joinpath("prompts", *f"{name}.md".split("/"))
    return resource.read_text(encoding="utf-8").strip()
