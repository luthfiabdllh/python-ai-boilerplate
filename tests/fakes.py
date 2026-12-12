"""A minimal module used to exercise the module system end to end.

It shows every hook a real module uses: a command + query handler on the
buses, an event subscriber, a route, a health check and a lifespan.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from fastapi import APIRouter

from app.core.health import HealthStatus
from app.core.http.deps import CommandBusDep, QueryBusDep
from app.core.http.envelope import ApiModel, ApiResponse, ok
from app.core.modules import ModuleContext
from app.shared.application.cqrs import Command, Query
from app.shared.application.events import EventPublisher
from app.shared.domain.errors import DomainError, NotFoundError
from app.shared.domain.events import DomainEvent


@dataclass(frozen=True)
class SaveNote(Command[str]):
    text: str


@dataclass(frozen=True)
class GetNote(Query[str]):
    id: str


@dataclass(frozen=True, kw_only=True)
class NoteSaved(DomainEvent):
    type = "notes.note-saved"
    text: str


class NoteBody(ApiModel):
    note_text: str


class NoteOut(ApiModel):
    note_id: str


@dataclass
class NotesModule:
    name: str = "notes"
    healthy: bool = True
    started: bool = False
    stopped: bool = False
    notes: dict[str, str] = field(default_factory=dict)
    seen_events: list[NoteSaved] = field(default_factory=list)

    def register(self, ctx: ModuleContext) -> None:
        module = self
        events: EventPublisher = ctx.container.event_bus

        class SaveNoteHandler:
            async def handle(self, command: SaveNote) -> str:
                note_id = f"n{len(module.notes) + 1}"
                module.notes[note_id] = command.text
                await events.publish([NoteSaved(aggregate_id=note_id, text=command.text)])
                return note_id

        class GetNoteHandler:
            async def handle(self, query: GetNote) -> str:
                if query.id not in module.notes:
                    raise NotFoundError("Note", query.id)
                return module.notes[query.id]

        async def on_saved(event: NoteSaved) -> None:
            module.seen_events.append(event)

        ctx.container.command_bus.register(SaveNote, SaveNoteHandler())
        ctx.container.query_bus.register(GetNote, GetNoteHandler())
        ctx.container.event_bus.subscribe(NoteSaved, on_saved)

        router = APIRouter(prefix="/notes", tags=["notes"])

        @router.post("", status_code=201)
        async def create(body: NoteBody, commands: CommandBusDep) -> ApiResponse[NoteOut]:
            return ok(NoteOut(note_id=await commands.execute(SaveNote(body.note_text))))

        @router.get("/{note_id}")
        async def read(note_id: str, queries: QueryBusDep) -> ApiResponse[str]:
            return ok(await queries.execute(GetNote(note_id)))

        @router.get("/boom/domain")
        async def domain_boom() -> None:
            raise DomainError("unavailable", "NOTES_DOWN", "Notes are down", {"retry": True})

        @router.get("/boom/crash")
        async def crash() -> None:
            raise RuntimeError("secret internals")

        ctx.include_router(router)

        async def health() -> HealthStatus:
            return HealthStatus(up=module.healthy, details={"notes": len(module.notes)})

        ctx.add_health_check("notes", health)

        @asynccontextmanager
        async def lifespan() -> AsyncIterator[None]:
            module.started = True
            yield
            module.stopped = True

        ctx.add_lifespan(lifespan)
