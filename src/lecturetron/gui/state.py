"""Immutable GUI state snapshots and project-scoped event delivery."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any

__all__ = ["WorkspaceEvent", "WorkspaceState", "WorkspaceStateStore"]


def _freeze(value: Any) -> Any:
    """Copy containers into immutable values before publishing a snapshot."""
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, set):
        return frozenset(_freeze(item) for item in value)
    return value


@dataclass(frozen=True, slots=True)
class WorkspaceEvent:
    kind: str
    project: str | None = None
    payload: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "payload", _freeze(self.payload))


@dataclass(frozen=True, slots=True)
class WorkspaceState:
    project: str | None = None
    page: str = "Overview"
    snapshot: Mapping[str, Any] = field(default_factory=dict)
    selected: Mapping[str, Any] = field(default_factory=dict)
    dirty: bool = False
    revision: int = 0
    last_event: WorkspaceEvent | None = None
    events: tuple[WorkspaceEvent, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "snapshot", _freeze(self.snapshot))
        object.__setattr__(self, "selected", _freeze(self.selected))


class WorkspaceStateStore:
    """Publish whole immutable snapshots and project-scoped change events."""

    def __init__(self, initial: WorkspaceState | None = None) -> None:
        self._state = initial or WorkspaceState()
        self._listeners: list[Callable[[WorkspaceState], None]] = []

    @property
    def state(self) -> WorkspaceState:
        return self._state

    def subscribe(self, listener: Callable[[WorkspaceState], None]) -> Callable[[], None]:
        self._listeners.append(listener)

        def unsubscribe() -> None:
            if listener in self._listeners:
                self._listeners.remove(listener)

        return unsubscribe

    def publish(self, state: WorkspaceState) -> WorkspaceState:
        self._state = state
        for listener in tuple(self._listeners):
            listener(state)
        return state

    def update(self, **changes: Any) -> WorkspaceState:
        changes.setdefault("revision", self._state.revision + 1)
        return self.publish(replace(self._state, **changes))

    def apply_event(self, event: WorkspaceEvent | Mapping[str, Any]) -> WorkspaceState:
        if isinstance(event, WorkspaceEvent):
            change = event
        else:
            payload = event.get("payload", {})
            change = WorkspaceEvent(
                kind=str(event.get("type", "workspace.changed")),
                project=str(event["project"]) if event.get("project") is not None else None,
                payload=payload if isinstance(payload, Mapping) else {},
            )
        project = change.project or self._state.project
        project_changed = project != self._state.project
        snapshot = {} if project_changed else dict(self._state.snapshot)
        snapshot.update(change.payload)
        return self.update(
            project=project,
            snapshot=snapshot,
            selected={} if project_changed else self._state.selected,
            dirty=False if project_changed else self._state.dirty,
            last_event=change,
            events=(*self._state.events, change)[-100:],
        )
