"""Available modules, by the name used in `MODULES`.

Each entry is a factory that imports the module lazily, so a disabled module
(and its heavy dependencies) is never imported. Modules never import each
other: they talk through the buses and `app.shared.contracts`.
"""

from app.core.modules import AppModule, ModuleFactory


def _chat() -> AppModule:
    from app.modules.chat.module import ChatModule

    return ChatModule()


def _rag() -> AppModule:
    from app.modules.rag.module import RagModule

    return RagModule()


def _inference() -> AppModule:
    from app.modules.inference.module import InferenceModule

    return InferenceModule()


def _agents() -> AppModule:
    from app.modules.agents.module import AgentsModule

    return AgentsModule()


# generator:factories  # noqa: ERA001


AVAILABLE_MODULES: dict[str, ModuleFactory] = {
    "chat": _chat,
    "rag": _rag,
    "inference": _inference,
    "agents": _agents,
    # generator:modules  # noqa: ERA001
}
