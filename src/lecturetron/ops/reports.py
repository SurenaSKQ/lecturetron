"""The reports every surface renders, in a shape a script can read.

The window and the terminal interface show a project list, a chunk plan, a
transcript, a machine report and a catalog. A script wants the same things
in a shape it can read, and it wants them from whichever surface it
starts.

The payloads live here, next to the records they come from, so the three
surfaces cannot drift apart. The shapes match what the terminal already
prints as JSON.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from lecturetron.errors import LectureTronError
from lecturetron.ops.common import RequestOptions

__all__ = ["REPORTS", "report_names", "report_payload"]

#: The reports a surface can print.
REPORTS = (
    "projects",
    "info",
    "plan",
    "transcript",
    "doctor",
    "models",
    "variants",
    "profiles",
)


def report_names() -> tuple[str, ...]:
    """The names of the reports, for a help text."""
    return REPORTS


def report_payload(
    report: str,
    *,
    project: str | None = None,
    options: RequestOptions | None = None,
    projects_dir: Path | None = None,
) -> Any:
    """The payload of a report, ready to be written as JSON.

    The "auto" report is the project list when no project is named, and
    the details of that project when one is.
    """
    name = _resolve(report, project)
    options = options or RequestOptions()

    if name == "projects":
        from lecturetron.ops.projects import list_projects

        return [row.summary for row in list_projects(projects_dir=projects_dir, options=options)]

    if name == "info":
        from lecturetron.ops.projects import project_info

        if project is None:
            msg = "the info report needs a project"
            raise LectureTronError(msg)
        return project_info(project, projects_dir=projects_dir).as_json()

    if name == "plan":
        from lecturetron.ops.run import plan_for

        if project is None:
            msg = "the plan report needs a project"
            raise LectureTronError(msg)
        return plan_for(
            project,
            options=options,
            projects_dir=projects_dir,
            log_to_console=False,
        ).as_json()

    if name == "transcript":
        from lecturetron.ops.transcripts import transcript_window

        if project is None:
            msg = "the transcript report needs a project"
            raise LectureTronError(msg)
        window = transcript_window(project, projects_dir=projects_dir, limit=100_000)
        return [segment.model_dump(mode="json", exclude_none=True) for segment in window.segments]

    if name == "doctor":
        from lecturetron.ops.info import doctor_report

        return doctor_report(options, log_to_console=False).as_json()

    if name == "models":
        from lecturetron.ops.info import models_rows

        return models_rows()

    if name == "variants":
        from lecturetron.ops.info import variant_rows

        return [row.as_json() for row in variant_rows()]

    if name == "profiles":
        from lecturetron.ops.info import profiles_rows

        return [{"name": name_, "description": text} for name_, text in profiles_rows()]

    msg = f"unknown report {report!r}; known: {', '.join(REPORTS)}"
    raise LectureTronError(msg)


def _resolve(report: str, project: str | None) -> str:
    """Turn "auto" into the report that fits."""
    if report != "auto":
        return report
    return "projects" if project is None else "info"
