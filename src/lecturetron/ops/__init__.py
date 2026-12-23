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
    project_config_overrides,
    project_config_reset,
    project_config_set,
    project_config_set_many,
)
from lecturetron.ops.events import WorkspaceEvent, event
from lecturetron.ops.exports import (
    copy_export_path,
    export_history,
    export_range,
    open_export_folder,
    reveal_export,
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
from lecturetron.ops.jobs import (
    JobSnapshot,
    active_run,
    chunk_diagnostics,
    job_status,
    rerun_range,
    retry_failed_chunks,
    run_history,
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
from lecturetron.ops.revisions import (
    RevisionRecord,
    RevisionSnapshot,
    add_review_note,
    create_revision,
    delete_segment,
    diff_revisions,
    edit_segment,
    list_revisions,
    load_revision,
    mark_resolved,
    merge_segments,
    publish_revision,
    restore_original,
    revert_revision,
    set_review_flag,
    split_segment,
)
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
from lecturetron.ops.workspace import ActivityItem, ProjectOverview, workspace_snapshot

__all__ = [
    "REPORTS",
    "STARTER_CONFIG",
    "ActivityItem",
    "AddSourcesResult",
    "CleanResult",
    "ConfigView",
    "ConvertResult",
    "CreateProjectResult",
    "DoctorReport",
    "ExportResult",
    "JobSnapshot",
    "ModelVariantRow",
    "PlanInfo",
    "ProbeRow",
    "ProjectDetails",
    "ProjectOverview",
    "ProjectRow",
    "RecordResult",
    "RequestOptions",
    "RevisionRecord",
    "RevisionSnapshot",
    "RunControl",
    "RunOptions",
    "RunOutcome",
    "TranscriptWindow",
    "WorkspaceEvent",
    "active_run",
    "add_review_note",
    "add_sources",
    "chunk_diagnostics",
    "clean_project",
    "config_env_vars",
    "config_get",
    "config_init",
    "config_paths",
    "config_set",
    "config_view",
    "configure_logging",
    "convert_model",
    "copy_export_path",
    "create_project",
    "create_revision",
    "delete_segment",
    "diff_revisions",
    "doctor_report",
    "edit_segment",
    "event",
    "export_history",
    "export_range",
    "export_transcript",
    "format_hms",
    "hub_check",
    "job_status",
    "list_projects",
    "list_revisions",
    "load_revision",
    "mark_resolved",
    "merge_segments",
    "model_fits",
    "models_rows",
    "open_export_folder",
    "open_project",
    "plan_for",
    "plan_for_project",
    "probe_files",
    "profiles_rows",
    "project_config_overrides",
    "project_config_reset",
    "project_config_set",
    "project_config_set_many",
    "project_info",
    "projects_root",
    "projects_root_label",
    "publish_revision",
    "record_audio",
    "remove_project",
    "report_names",
    "report_payload",
    "rerun_range",
    "resolve_project",
    "restore_original",
    "resume_project",
    "retry_failed_chunks",
    "reveal_export",
    "revert_revision",
    "run_history",
    "run_project",
    "set_review_flag",
    "settings_for",
    "settings_for_run",
    "split_segment",
    "transcript_window",
    "user_config_path",
    "variant_rows",
    "vram_picture",
    "workspace_snapshot",
]
