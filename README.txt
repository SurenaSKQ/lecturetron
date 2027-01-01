+==================================================================+
| LECTURETRON                                                      |
+==================================================================+

LectureTron is a Rust desktop and command-line workspace for long-form lecture
transcription. It is designed for Persian and multilingual recordings, noisy
classroom audio, resumable runs, transcript correction, and revision-aware
exports.

The Rust rewrite is the active product. The retained Python application remains
available for compatibility tests and read-only project import during the
transition period.

WHAT THE RUST APPLICATION PROVIDES
==================================

  +----------------------+----------------------------------------------+
  | surface              | purpose                                      |
  +----------------------+----------------------------------------------+
  | lecturetron          | scripted project, run, review and export    |
  | lecturetron-gui      | GPUI project workspace for daily use        |
  | lecturetron-ops      | shared workflow services                    |
  | Python compatibility | legacy tests and Python-project import      |
  +----------------------+----------------------------------------------+

The GUI contains Projects, Overview, Audio and transcript review, Runs, Exports,
Settings, Models Hub, Downloads and Doctor views. It uses immutable workspace
snapshots and typed events, while project records and run state remain persisted
in the project store.

SUPPORTED WORKFLOWS
===================

  * Create or import a project and add multiple recordings.
  * Discover, download, verify and reuse catalog models.
  * Select an inference engine, device, model and profile for a run.
  * Plan bounded chunks using model limits, VAD regions and silence-aware cuts.
  * Run on CPU, AMD Vulkan/VkCompute, or NVIDIA CUDA when the native feature and
    hardware are available.
  * Pause, cancel, resume and retry runs without discarding completed chunks.
  * Review synchronized waveform and transcript data for each source file.
  * Edit a named transcript revision while preserving immutable engine output.
  * Add notes and review flags, publish or cancel a draft, and undo or redo edits.
  * Export one source, several sources, or an aggregate revision to text, SRT,
    VTT, JSON, Markdown, or DOCX.
  * Import a Python project into a new Rust project without modifying the source.

BACKENDS AND DEVICES
====================

The model catalog records the model artifact, adapter, languages, timing
capabilities, device paths and evidence state. A run persists the resolved model,
artifact digest, profile, API and device so the GUI and CLI show what actually
ran.

  +-----------------+-----------------------------------------------+
  | adapter         | device paths                                  |
  +-----------------+-----------------------------------------------+
  | Wavo            | CPU and Vulkan through wgpu                   |
  | whisper.cpp     | CPU; Vulkan and CUDA with feature builds      |
  | transcribe.cpp  | CPU and Vulkan; CUDA on Linux/NVIDIA upstream |
  | TinyASR         | CPU prototype; on-demand 30–38 MiB language bundles |
  | HTTP ASR        | remote server selected by its own deployment  |
  +-----------------+-----------------------------------------------+

Vulkan/VkCompute is a first-class path for AMD hardware. CUDA support requires
an NVIDIA device and a build with the matching native feature. A feature build,
model download or doctor report does not count as physical device or quality
qualification by itself.

REQUIREMENTS
============

  * Rust 1.100 or newer, with Cargo.
  * Windows, Linux or macOS for the core and CLI. GPUI desktop support follows
    the platform support of the pinned GPUI revision.
  * A native build toolchain for the selected adapter.
  * Vulkan SDK for Vulkan feature builds.
  * CUDA toolkit and a compatible NVIDIA driver for CUDA feature builds.
  * Local model artifacts for offline or native runs. The repository never
    commits model weights or real lecture recordings.

BUILD AND RUN
=============

Build and test the workspace:

  cargo fmt --all -- --check
  cargo clippy --workspace --all-targets -- -D warnings
  cargo test --workspace --all-targets

Run the CLI and desktop application from the checkout:

  cargo run -p lecturetron-cli -- doctor
  cargo run -p lecturetron-cli -- models
  cargo run -p lecturetron-cli -- project list
  cargo run -p lecturetron-gui

The default build includes the shared core and Wavo path. Native adapters are
feature-gated so a CPU or Wavo build does not require a CUDA toolkit:

  cargo run -p lecturetron-cli --features transcribe-cpp -- doctor
  cargo run -p lecturetron-cli --features transcribe-vulkan -- doctor
  cargo run -p lecturetron-cli --features transcribe-cuda -- doctor
  cargo run -p lecturetron-cli --features whisper-cpp -- doctor
  cargo run -p lecturetron-cli --features whisper-vulkan -- doctor
  cargo run -p lecturetron-cli --features whisper-cuda -- doctor

TinyASR is available in the default build. It is intentionally CPU-only in
this prototype; selecting CUDA or Vulkan for a TinyASR model is rejected with
an actionable device message. Each language package is a compressed `.tzf.gz`
bundle, and the first fetch also installs the shared Silero VAD package under
the same models directory. The adapter preserves TinyASR word timings and
hotword biasing; translation to English and automatic language identification
remain future work.

Use scripts/build_rust_native.ps1 for a reproducible Windows native build. It
discovers the installed Vulkan SDK or CUDA toolkit, records the feature set and
prints executable digests used by later qualification reports.

FIRST CLI WORKFLOW
==================

Create a project and add recordings:

  cargo run -p lecturetron-cli -- project new "CS101 week 3" --projects-dir projects
  cargo run -p lecturetron-cli -- project add-audio projects/<project-id> lecture-part1.m4a
  cargo run -p lecturetron-cli -- project add-audio projects/<project-id> lecture-part2.m4a

Inspect the project and available models:

  cargo run -p lecturetron-cli -- project workspace projects/<project-id>
  cargo run -p lecturetron-cli -- models
  cargo run -p lecturetron-cli -- profiles
  cargo run -p lecturetron-cli -- project plan projects/<project-id>

Run, inspect and resume a transcription:

  cargo run -p lecturetron-cli -- project transcribe projects/<project-id> path/to/model.gguf --backend transcribe-cpp --cpu
  cargo run -p lecturetron-cli -- project runs projects/<project-id>
  cargo run -p lecturetron-cli -- project run-detail projects/<project-id> <run-id>
  cargo run -p lecturetron-cli -- project resume projects/<project-id> <run-id>

Review and export a revision:

  cargo run -p lecturetron-cli -- project revisions projects/<project-id>
  cargo run -p lecturetron-cli -- project transcript projects/<project-id> <revision-id>
  cargo run -p lecturetron-cli -- project draft projects/<project-id> <engine-revision-id> "Reviewed lecture"
  cargo run -p lecturetron-cli -- project edit-segment projects/<project-id> <draft-id> <segment-id> "Corrected text"
  cargo run -p lecturetron-cli -- project publish-revision projects/<project-id> <draft-id>
  cargo run -p lecturetron-cli -- project export projects/<project-id> <revision-id> --format srt --format markdown

MODELS AND STORAGE
==================

Models Hub and the models commands use the platform user-data directory
lecturetron/models by default. The installer streams into a partial file,
verifies the catalog SHA-256, publishes atomically and reuses a verified target.
Use models install for an offline catalog artifact and models licenses for the
attribution inventory.

  cargo run -p lecturetron-cli -- models fetch <variant>
  cargo run -p lecturetron-cli -- models install <variant> path/to/artifact.gguf
  cargo run -p lecturetron-cli -- models licenses --json

The GUI also checks the legacy working-directory models folder for compatibility.
Use an explicit models directory in CLI workflows when the artifact root must be
controlled by a script or release bundle.

PROJECT DATA AND RECOVERY
=========================

Projects contain source metadata, configuration, run history, chunk diagnostics,
immutable engine revisions, user revisions, review records and export history.
Writes use atomic publication and SQLite transactions. An interrupted project,
download, revision, chunk or export leaves either the previous valid state or a
recoverable pending state. Resuming a run reuses completed chunks only when the
source, model artifact, profile settings, plan and resolved device still match.

The planner is intentionally stronger than the old Python implementation. It
keeps short sources in one chunk when the model permits, respects model context
limits, prefers silence boundaries, preserves bounded context and keeps durable
per-chunk resume. Compatibility work must preserve these additions.

PYTHON TRANSITION PATH
======================

The Python application remains in src/ for compatibility and regression coverage.
The Rust importer reads a legacy project into a new Rust project, preserves the
original files in a compatibility archive and never rewrites the Python project
in place. The retained Python suite is run with:

  .venv\Scripts\python.exe -m pytest --basetemp=tmp\pytest-audit

The Python packaging extras are not the Rust runtime. Use Python 3.14 when a
legacy Python backend requires its optional native wheels.

RELEASE AND QUALIFICATION
=========================

Run scripts/qualify_rust.ps1 to produce a versioned planner, runtime,
cancellation/resume and evaluation report. Use
IncludeNativeRestart only when deliberate process termination is acceptable.
Use EvaluationApi cuda and CudaDevice for a physical CUDA quality run.

Stage and audit a release bundle:

  powershell -NoLogo -NoProfile -ExecutionPolicy Bypass -File scripts/stage_rust_release.ps1 -OutputDirectory tmp\release-stage -IncludeGui -ComputeApi vulkan
  powershell -NoLogo -NoProfile -ExecutionPolicy Bypass -File scripts/check_rust_release.ps1 -BundlePath tmp\release-stage -RequireGui -RequireNativeRuntime

The release checker covers native runtime declarations, file hashes, model
attribution, offline installation and reuse, clean-environment CPU inference,
relocated installation and packaged Python import. It does not replace physical
CUDA, 4 GB memory, cross-device quality or manual desktop acceptance.

DOCUMENTATION MAP
=================

  docs/architecture.txt                 Rust crate and workflow architecture
  docs/rust-rewrite-status.txt          current milestones and release gates
  docs/rust-compatibility-matrix.txt   Python baseline and Rust additions
  docs/roadmap.txt                      short milestone index
  docs/gpui-acceptance-checklist.txt   manual desktop acceptance checklist
  docs/release-artifact-checklist.txt  release bundle checks
  docs/chunking.txt                     planner details
  docs/persian.txt                      Persian normalization details
  docs/configuration.txt                configuration and profile details

Do not treat the ignored file tmp/rust-rewrite-plan.md as a distributable
document. It is the dated working ledger behind the tracked status assessment.
