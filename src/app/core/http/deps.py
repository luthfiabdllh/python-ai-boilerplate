"""FastAPI dependencies for presentation layers: routes only dispatch buses."""

from typing import Annotated, cast

from fastapi import Depends, Request

from app.core.config import Settings
from app.core.container import Container
from app.shared.application.cqrs import CommandBus, QueryBus


def get_container(request: Request) -> Container:
    return cast(Container, request.app.state.container)


def get_settings(request: Request) -> Settings:
    return get_container(request).settings


def get_command_bus(request: Request) -> CommandBus:
    return get_container(request).command_bus


def get_query_bus(request: Request) -> QueryBus:
    return get_container(request).query_bus


ContainerDep = Annotated[Container, Depends(get_container)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
CommandBusDep = Annotated[CommandBus, Depends(get_command_bus)]
QueryBusDep = Annotated[QueryBus, Depends(get_query_bus)]
