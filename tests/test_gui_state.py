"""Immutable state and event delivery for the desktop workspace."""

from __future__ import annotations

import pytest

from lecturetron.gui.state import WorkspaceEvent, WorkspaceState, WorkspaceStateStore


def test_workspace_snapshot_is_deeply_immutable() -> None:
    source = {"project": {"title": "Lecture"}, "activity": [{"label": "created"}]}
    state = WorkspaceState(snapshot=source)
    source["project"]["title"] = "changed"

    assert state.snapshot["project"]["title"] == "Lecture"
    assert state.snapshot["activity"][0]["label"] == "created"
    with pytest.raises(TypeError):
        state.snapshot["project"]["title"] = "changed"


def test_workspace_events_update_snapshots_and_notify_subscribers() -> None:
    store = WorkspaceStateStore()
    seen: list[WorkspaceState] = []
    unsubscribe = store.subscribe(seen.append)

    state = store.apply_event(
        WorkspaceEvent("export.created", "demo", {"export_count": 1, "last_path": "out.srt"})
    )
    store.apply_event({"type": "run.finished", "project": "demo", "payload": {"run_id": 7}})
    unsubscribe()
    store.update(page="Exports")

    assert state.project == "demo"
    assert state.snapshot["export_count"] == 1
    assert store.state.snapshot["run_id"] == 7
    assert store.state.last_event is not None
    assert store.state.last_event.kind == "run.finished"
    assert [event.kind for event in store.state.events] == ["export.created", "run.finished"]
    assert len(seen) == 2
