"""Immutable GUI state snapshots and event delivery."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

__all__ = ["WorkspaceState", "WorkspaceStateStore"]


@dataclass(frozen=True, slots=True)
class WorkspaceState:
    project: str | None = None
    page: str = "Overview"
    snapshot: Mapping[str, Any] = field(default_factory=dict)
    selected: Mapping[str, Any] = field(default_factory=dict)
    dirty: bool = False


class WorkspaceStateStore:
    """Publish whole state snapshots so views never reload each other."""

    def __init__(self, initial: WorkspaceState | None = None) -> None:
        self._state = initial or WorkspaceState()
        self._listeners: list[Callable[[WorkspaceState], None]] = []

    @property
    def state(self) -> WorkspaceState:
        return self._state

    def subscribe(self, listener: Callable[[WorkspaceState], None]) -> None:
        self._listeners.append(listener)

    def publish(self, state: WorkspaceState) -> WorkspaceState:
        self._state = state
        for listener in tuple(self._listeners):
            listener(state)
        return state

    def update(self, **changes: Any) -> WorkspaceState:
        return self.publish(replace(self._state, **changes))

    def apply_event(self, event: Mapping[str, Any]) -> WorkspaceState:
        payload = event.get("payload")
        changes: dict[str, Any] = {}
        if event.get("project") is not None:
            changes["project"] = event.get("project")
        if isinstance(payload, Mapping):
            snapshot = dict(self._state.snapshot)
            snapshot.update(payload)
            changes["snapshot"] = snapshot
        return self.update(**changes)
