"""Shared command implementations for every presentation surface.

cli/, tui/ and gui/ hold no business logic. Each command in this package
receives plain values, does its work through pipeline/ and its neighbours, and
returns a plain record for a surface to render. A command exists once, so a
surface that skips one is a bug in that surface, and tests/test_ops.py covers
it once for all three.

    cli/main.py  -->  ops/  -->  pipeline/, audio/, backends/, export/
    tui/         -->  ops/
    gui/         -->  ops/

Failures raise LectureTronError so every surface renders the same error shape.
Progress comes back through a ProgressReporter, and a RunControl lets the
caller stop a run the way Ctrl+C does.
"""

from __future__ import annotations

from lecturetron.ops.common import (
    RequestOptions,
    configure_logging,
    format_hms,
    open_project,
    projects_root,
    projects_root_label,
    resolve_project,
    settings_for,
    user_config_path,
)
from lecturetron.ops.config_ops import (
    STARTER_CONFIG,
    ConfigView,
    config_env_vars,
    config_get,
    config_init,
    config_paths,
    config_set,
    config_view,
)
from lecturetron.ops.info import (
    DoctorReport,
    ModelVariantRow,
    PlanInfo,
    ProbeRow,
    doctor_report,
    hub_check,
    model_fits,
    models_rows,
    plan_for_project,
    probe_files,
    profiles_rows,
    variant_rows,
    vram_picture,
)
from lecturetron.ops.projects import (
    AddSourcesResult,
    CleanResult,
    CreateProjectResult,
    ProjectDetails,
    ProjectRow,
    add_sources,
    clean_project,
    create_project,
    list_projects,
    project_info,
    remove_project,
)
from lecturetron.ops.recording import ConvertResult, RecordResult, convert_model, record_audio
from lecturetron.ops.reports import REPORTS, report_names, report_payload
from lecturetron.ops.run import (
    RunControl,
    RunOptions,
    RunOutcome,
    plan_for,
    resume_project,
    run_project,
    settings_for_run,
)
from lecturetron.ops.transcripts import (
    ExportResult,
    TranscriptWindow,
    export_transcript,
    transcript_window,
)

__all__ = [
    "REPORTS",
    "STARTER_CONFIG",
    "AddSourcesResult",
    "CleanResult",
    "ConfigView",
    "ConvertResult",
    "CreateProjectResult",
    "DoctorReport",
    "ExportResult",
    "ModelVariantRow",
    "PlanInfo",
    "ProbeRow",
    "ProjectDetails",
    "ProjectRow",
    "RecordResult",
    "RequestOptions",
    "RunControl",
    "RunOptions",
    "RunOutcome",
    "TranscriptWindow",
    "add_sources",
    "clean_project",
    "config_env_vars",
    "config_get",
    "config_init",
    "config_paths",
    "config_set",
    "config_view",
    "configure_logging",
    "convert_model",
    "create_project",
    "doctor_report",
    "export_transcript",
    "format_hms",
    "hub_check",
    "list_projects",
    "model_fits",
    "models_rows",
    "open_project",
    "plan_for",
    "plan_for_project",
    "probe_files",
    "profiles_rows",
    "project_info",
    "projects_root",
    "projects_root_label",
    "record_audio",
    "remove_project",
    "report_names",
    "report_payload",
    "resolve_project",
    "resume_project",
    "run_project",
    "settings_for",
    "settings_for_run",
    "transcript_window",
    "user_config_path",
    "variant_rows",
    "vram_picture",
]
