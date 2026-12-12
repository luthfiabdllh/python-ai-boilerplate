"""Available modules, by the name used in `MODULES`.

Each entry is a factory that imports the module lazily, so a disabled module
(and its heavy dependencies) is never imported. Modules never import each
other: they talk through the buses and `app.shared.contracts`.
"""

from app.core.modules import ModuleFactory

AVAILABLE_MODULES: dict[str, ModuleFactory] = {
    # generator:modules  # noqa: ERA001
}
