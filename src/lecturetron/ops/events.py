"""Small immutable event records used to refresh workspace read models."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

__all__ = ["WorkspaceEvent", "event"]


@dataclass(frozen=True, slots=True)
class WorkspaceEvent:
    kind: str
    at: str
    project: str = ""
    payload: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "type": self.kind,
            "at": self.at,
            "project": self.project,
            "payload": dict(self.payload),
        }


def event(
    kind: str, *, project: str = "", payload: Mapping[str, Any] | None = None
) -> WorkspaceEvent:
    return WorkspaceEvent(
        kind=kind,
        at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        project=project,
        payload=dict(payload or {}),
    )
