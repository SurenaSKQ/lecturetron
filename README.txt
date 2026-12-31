+==================================================================+
| LECTURETRON                                                      |
+==================================================================+

Terminal-first transcription for lectures that run for hours.

LECTURETRON handles the case where a plain whisper command falls over: a
90-minute lecture recorded on a phone in a noisy room, in Persian, that you want
as readable text and as subtitles, and that you can stop, resume and re-run on
another model without losing the finished work.

  lecturetron project new "CS101 - week 3" lecture-part1.m4a lecture-part2.m4a
  lecturetron run cs101-week-3 --profile tiny-vram
  lecturetron show cs101-week-3 --start 1800 --end 2400
  lecturetron export cs101-week-3 --formats srt md json


WHY THIS EXISTS
===============

HOUR-LONG OR MULTI-HOUR INPUT
  LECTURETRON plans chunks around silence, transcribes one at a time,
  checkpoints each and merges the results. Peak memory holds one chunk rather
  than one lecture.

INTERRUPTION
  LECTURETRON commits every chunk result to SQLite, and lecturetron resume
  picks up at the chunk boundary. Ctrl+C is a normal outcome rather than a
  failure.

A SMALL GPU (4 GB VRAM)
  The catalogue records the VRAM each model needs. Quantization, batch size, chunk
  length and dtype all target a 4 GB card first.

MODEL CHOICE
  One ASRBackend interface and an optional LLM correction pass. Switching costs
  one flag: --model.

PERSIAN QUALITY
  An idempotent normalizer: letter forms, ZWNJ (نیم‌فاصله), Persian digits,
  tatweel, fillers, and hallucinated [Music]-style tags.

NOISY RECORDINGS
  Spectral-gated denoising, a noise profile estimated from room tone, loudness
  normalisation, and a temperature ladder that recovers from decoder collapse.


INSTALL
=======

The core CLI is small and needs no ML stack:

  pip install -e ".[audio]"

Everything, including the heavy inference extras:

  pip install -e ".[all,dev]"      # or: make dev

Extras stay separate, so you install only the ones you need:

  +----------------+--------------------------------------------+
  | extra          | brings                                     |
  +----------------+--------------------------------------------+
  | audio          | numpy, soundfile                           |
  +----------------+--------------------------------------------+
  | dsp            | scipy, librosa, noisereduce, pyloudnorm    |
  +----------------+--------------------------------------------+
  | faster-whisper | CTranslate2 Whisper inference, the default |
  +----------------+--------------------------------------------+
  | torch          | PyTorch, needed by the HF-native backends  |
  +----------------+--------------------------------------------+
  | transformers   | the HF-native backends on top of torch     |
  +----------------+--------------------------------------------+
  | llm            | HTTP client for LLM post-processing        |
  +----------------+--------------------------------------------+
  | export         | python-docx                                |
  +----------------+--------------------------------------------+
  | tui            | textual terminal UI                        |
  +----------------+--------------------------------------------+
  | gui            | PyQt6 desktop window                       |
  +----------------+--------------------------------------------+
  | live           | sounddevice, for lecturetron record        |
  +----------------+--------------------------------------------+

Python 3.10 or newer. ffmpeg on PATH for input that is not already wav or flac.
The faster-whisper extra is available through Python 3.14. On Python 3.15,
lecturetron[all,dev] skips that optional backend until ONNX Runtime publishes
compatible wheels; use Python 3.14 for local CTranslate2 Whisper inference.
Run lecturetron doctor to check a machine.


QUICK START
===========

  # 1. see what this machine can do
  lecturetron doctor

  # 2. what can I run here?
  lecturetron models
  lecturetron profiles

  # 3. create a project (probe only first, to verify the inputs)
  lecturetron project new "CS101 - week 3" lecture.m4a --dry-run
  lecturetron project new "CS101 - week 3" lecture.m4a

  # 4. inspect the chunk plan without loading any model
  lecturetron plan cs101-week-3 --chunk-seconds 30

  # 5. transcribe (Ctrl+C any time; rerun to resume)
  lecturetron run cs101-week-3 --profile tiny-vram

  # 6. read, re-export, compare
  lecturetron show cs101-week-3 --start 1800 --end 2100
  lecturetron status cs101-week-3
  lecturetron export cs101-week-3 --formats srt vtt md

THREE SURFACES, ONE COMMAND SET
==============================

  lecturetron <command>     the terminal, typed
  lecturetron tui           the terminal, keyed: o opens the command palette
  lecturetron gui           a PyQt window: Project, Run, Transcript, Tools, Config

All three run the same commands. Only the TUI needs
`pip install 'lecturetron[tui]'`, only the window needs
`pip install 'lecturetron[gui]'`, and the other two work without either extra.

Both surfaces take the same two options the terminal does:

  lecturetron gui --dir /data/courses     look at another projects directory
  lecturetron gui --json --report doctor  print a report and exit

The reports are the project list, a project's details, the chunk plan, the
transcript, the machine report, the model catalog, the quantized variants and
the profiles. The directory also comes from the environment, through
LECTURETRON_PATHS__PROJECTS_DIR, or from the config file, through
paths.projects_dir. docs/configuration.txt has the details.

In the TUI, press o for the palette and r to run the selected project with the
full option set. The palette lists every command the CLI takes, from new
project and export to doctor and config set.

In the window those commands sit in the menus and on a toolbar, and the long
ones run on a background thread so the window keeps drawing. A run stops the
way Ctrl+C stops it, from the CLI, from the TUI's cancel action or from the
Cancel button beside the progress, and every chunk committed before the stop
stays cached.

The window draws what the pipeline computed rather than printing it. The
transcript tints the words the model was unsure of and shows the confidence of
each segment, the chunk plan is a timeline of the recording, and a run shows
its progress as a grid of chunks. The audio sits above the transcript: click a
line to hear it, and the transcript follows the playhead.


RUST REWRITE STATUS
===================

The Rust workspace now has a shared workflow core, CLI, and GPUI desktop
workspace. The GPUI app includes project creation and Python-project import,
overview, transcript revisions, audio review, run history, exports, settings,
machine diagnostics, and a command palette. Both surfaces call the same ops
services. Workspace events refresh affected project data after workflow
changes; persisted project records remain authoritative. Missing audio sources
can be relinked from the Overview or with
`lecturetron project relink-source <project> <source-id> <audio>`; the selected
audio must match the saved SHA-256 so existing run and transcript links remain
valid.

The audio path streams WAV, FLAC, MP3, AAC/M4A, Ogg/Vorbis, AIFF, and CAF into
bounded mono 16 kHz blocks, and it exposes streamed min/max/RMS waveform
summaries. Runs persist chunk output and diagnostics, resume only when source,
model artifact, profile settings, and resolved device still match, and reuse
completed chunks. Energy VAD and the configuration-driven planner skip long
silences, pack nearby speech, optionally retain silence chunks, and bound
context to the adapter window. Audio preparation applies configured high-pass,
pre-emphasis, spectral gate, and loudness controls on bounded blocks.

The default wavo adapter accepts GGUF models and provides CPU and Vulkan
execution. The optional whisper.cpp adapter accepts GGML models and provides
CPU builds with feature-gated CUDA and Vulkan support. The optional
transcribe.cpp adapter accepts GGUF models and provides CPU and Vulkan builds
on Windows and Linux; its upstream CUDA route is Linux/NVIDIA. Native CUDA and
Vulkan builds are feature-gated and require the relevant SDK or toolkit at
build time. Backend build support does not establish model quality or hardware
qualification. The optional HTTP adapter supports OpenAI-compatible ASR servers
through the same project run, checkpoint, and revision store. See
docs/rust-http-asr.txt for setup.

Persian cleanup is an explicit revision command. It applies letter, digit,
punctuation, half-space, filler, and repetition rules to a new draft while
preserving engine output. Segment and word timing reflow preserves total
duration, and transcript edits remain separate from the raw engine revision.
The Python-project importer copies projects into a new Rust project and keeps
the original manifest, transcripts, exports, and legacy state database in an
archive.

The AMD Radeon RX 5700 XT Vulkan path has run real model smoke and benchmark
inference. A Qwen3-ASR 1.7B Q8_0 sample over eight clean Persian FLEURS clips
measured about 2.62 GB peak device use at 20 ms sampling. This is not a quality
qualification, an allocation limit, a noisy or multi-hour result, or a 4 GB
device test. CUDA needs a real NVIDIA device for runtime qualification. The
current AMD clean/noisy model matrix is recorded as diagnostic evidence; it is
not a release qualification until the same matrix is repeated on the target
NVIDIA and 4 GB hardware. Acoustic boundary refinement and Silero VAD remain
open release gates. The prioritized Rust rewrite assessment and acceptance
criteria are maintained in `docs/rust-rewrite-status.txt`; the explicit
Python-to-Rust compatibility matrix is in
`docs/rust-compatibility-matrix.txt`; the detailed dated evidence ledger
remains in the ignored working file `tmp/rust-rewrite-plan.md`.
The short roadmap index is `docs/roadmap.txt`; it points to the status
assessment rather than maintaining a second, stale task list.

The current release-qualification harness is
`scripts/qualify_rust.ps1`. It combines planner, cancellation/resume, CPU,
Vulkan, CUDA smoke, and pinned Persian evaluation checks into a versioned report under
ignored `tmp/rust-qualification`; use the same harness for NVIDIA CUDA and 4 GB
qualification when those devices are available.
Pass `-IncludeNativeRestart -NativeRestartComputeApi cpu|vulkan|cuda` to add
the real process-loss restart smoke to that report. This option deliberately
terminates a worker process and is therefore opt-in.
For CUDA quality runs, pass `-EvaluationApi cuda -CudaDevice <index>`; the
evaluator selects transcribe.cpp for that API and keeps the same pinned corpus.

Models Hub, `lecturetron models fetch`, `lecturetron models install`, and
`lecturetron models licenses` use
the platform user-data directory `lecturetron/models` by default, matching the
Python configuration contract. `models install` accepts an offline catalog
artifact, verifies its format and pinned SHA-256, and publishes it atomically
for later discovery. `models licenses --json` emits the repository, exact
revision, SHA-256, and declared license for every catalog variant; missing
licenses are marked for verification before distribution. The GUI still
searches the old working-directory `models` folder as a legacy fallback; pass
`--models-dir` to the CLI when an explicit artifact root is needed.

  cargo run -p lecturetron-cli -- doctor
  cargo run -p lecturetron-cli -- models
  cargo run -p lecturetron-cli -- models licenses --json > model-attributions.json
  cargo run -p lecturetron-cli -- models install qwen3-asr-0.6b path/to/Qwen3-ASR-0.6B-Q8_0.gguf
  cargo run -p lecturetron-cli -- profiles
  cargo run -p lecturetron-cli -- config validate --profile tiny-vram
  cargo run -p lecturetron-cli -- project new "CS101 week 3"
  cargo run -p lecturetron-cli -- project list
  cargo run -p lecturetron-cli -- project import-python path/to/python-project --projects-dir projects
  cargo run -p lecturetron-cli -- project http-asr projects/project-id --base-url http://127.0.0.1:8080/v1 --model-id served-model
  cargo run -p lecturetron-cli -- project add-audio projects/project-id lecture.wav
  cargo run -p lecturetron-cli -- project runs projects/project-id
  cargo run -p lecturetron-cli -- project normalize-revision projects/project-id engine-revision-id "Persian cleanup"
  cargo run -p lecturetron-cli -- project transcript projects/project-id normalized-revision-id
  cargo run -p lecturetron-cli -- project transcribe projects/project-id models/whisper-tiny-Q8_0.gguf
  cargo run -p lecturetron-cli -- project transcribe projects/project-id models/whisper-small.gguf --backend wavo --vulkan
  cargo run -p lecturetron-cli --features whisper-cpp -- project transcribe projects/project-id models/whisper-small.bin --backend whisper-cpp
  cargo run -p lecturetron-cli --features whisper-cuda -- project transcribe projects/project-id models/whisper-small.bin --backend whisper-cpp --cuda-device 0
  cargo run -p lecturetron-cli --features whisper-vulkan -- project transcribe projects/project-id models/whisper-small.bin --backend whisper-cpp --vulkan
  cargo run -p lecturetron-cli --features transcribe-cpp -- project transcribe projects/project-id models/Qwen3-ASR-0.6B-Q8_0.gguf --backend transcribe-cpp --cpu
  cargo run -p lecturetron-cli --features transcribe-vulkan -- project transcribe projects/project-id models/Qwen3-ASR-0.6B-Q8_0.gguf --backend transcribe-cpp --vulkan
  cargo run -p lecturetron-cli -- project transcribe projects/project-id models/whisper-tiny-Q8_0.gguf --cpu --profile lecture
  cargo run -p lecturetron-cli -- project resume projects/project-id run-id models/whisper-tiny-Q8_0.gguf --cpu --profile lecture
  cargo run -p lecturetron-cli -- project revisions projects/project-id
  cargo run -p lecturetron-cli -- project transcript projects/project-id engine-revision-id
  cargo run -p lecturetron-cli -- project draft projects/project-id engine-revision-id "Reviewed lecture"
  cargo run -p lecturetron-cli -- project edit-segment projects/project-id draft-revision-id segment-id "Corrected text"
  cargo run -p lecturetron-cli -- project publish-revision projects/project-id draft-revision-id
  cargo run -p lecturetron-cli -- project export projects/project-id published-revision-id --format txt,srt,vtt,json
  cargo run -p lecturetron-cli -- project exports projects/project-id

The whisper-cpp feature compiles the CPU adapter. The whisper-cuda feature also
requires the CUDA toolkit and CUDA_PATH to be set while building. A CUDA build
does not change the wavo Vulkan route; use --backend wavo for Vulkan inference.
For HTTP ASR, GPU and model settings belong to the server process; local device
flags do not choose the server's compute backend.

For a reproducible native release build on Windows, use the build helper. It
discovers a complete installed Vulkan SDK or CUDA toolkit when the environment
variable is not exported, sets it for the child cargo process, and prints the
feature set and executable digests used by qualification:

  powershell -NoLogo -NoProfile -ExecutionPolicy Bypass -File scripts/build_rust_native.ps1 -ComputeApi vulkan > tmp\rust-native-build.json
  powershell -NoLogo -NoProfile -ExecutionPolicy Bypass -File scripts/build_rust_native.ps1 -ComputeApi cuda -Gui

  powershell -NoLogo -NoProfile -ExecutionPolicy Bypass -File scripts/qualify_rust.ps1 -BuildMetadataPath tmp\rust-native-build.json

Those defaults build the transcribe.cpp adapter used by the qualification
harness. To produce a combined whisper.cpp/transcribe.cpp artifact, pass the
feature list explicitly, for example
`-Features transcribe-vulkan,whisper-vulkan`.

Use `-DryRun` to inspect SDK discovery and the exact cargo command without
compiling. Qualification reports must use the resulting feature-enabled
executable rather than a cached artifact from another feature set.

Stage a release bundle with a hash manifest after building:

  powershell -NoLogo -NoProfile -ExecutionPolicy Bypass -File scripts/stage_rust_release.ps1 -OutputDirectory tmp\release-stage -IncludeGui -ComputeApi vulkan -BuildMetadataPath tmp\rust-native-build.json
  powershell -NoLogo -NoProfile -ExecutionPolicy Bypass -File scripts/check_rust_release.ps1 -BundlePath tmp\release-stage -RequireGui -RequireNativeRuntime -OfflineArtifact path\to\model.gguf -OfflineVariant transcribe-qwen3-asr-0.6b-q8_0

Add `-RuntimeSmokeAudio path\to\short.wav -RuntimeSmokeModel
path\to\model.gguf` to the checker to require a real staged inference in the
same report. The default runtime smoke API is CPU; select Vulkan or CUDA with
`-RuntimeSmokeComputeApi` when that runtime is available. Add
`-RuntimeSmokeCleanEnvironment` to clear developer Vulkan/CUDA SDK variables
and toolkit PATH entries during the smoke.
Add `-InstallSmokeAudio path\to\short.wav -InstallSmokeModel path\to\model.gguf`
to copy the bundle to a fresh install directory and run the clean-environment
smoke from the relocated files.
Add `-PythonImportSmokeAudio path\to\short.wav` to include the packaged
Python-project import compatibility check in the same report.

Run one real artifact-backed CPU inference directly from the staged bundle:

  powershell -NoLogo -NoProfile -ExecutionPolicy Bypass -File scripts/smoke_release_bundle.ps1 -BundlePath tmp\release-stage -AudioPath path\to\short.wav -ModelArtifact path\to\model.gguf -ComputeApi cpu

The smoke verifies model loading, the resolved API, chunk completion, and a
published output revision. It is a packaging/runtime check, not a quality or
hardware-fit benchmark.

Exercise the packaged Python-project compatibility path with a synthetic
legacy project:

  powershell -NoLogo -NoProfile -ExecutionPolicy Bypass -File scripts/smoke_python_import.ps1 -BundlePath tmp\release-stage -AudioPath path\to\short.wav

The import smoke verifies that the original manifest and audio remain
unchanged and that the Rust project archives the legacy files and engine
transcript.

To exercise native process-loss recovery on a real local adapter, run the
manual restart smoke. It kills the CLI after the run is persisted, resumes the
same run, and writes the complete evidence under ignored `tmp`:

  powershell -NoLogo -NoProfile -ExecutionPolicy Bypass -File scripts/smoke_native_restart.ps1 -ComputeApi vulkan

Use `-ComputeApi cpu` or `-ComputeApi cuda` for the corresponding adapter.
This smoke is a recovery check, not a quality or hardware-fit benchmark.
The same check can be included in the versioned qualification report with
`scripts/qualify_rust.ps1 -IncludeNativeRestart -NativeRestartComputeApi cpu`.

Python projects can be copied into a new Rust project with `project
import-python`. Audio sources are copied, and the original manifest, transcript
revisions, exports, and legacy state database are retained under
`legacy-python/` in the imported project. The engine transcript, readable user
revisions, their notes/flags, export history, and manifest run summaries are
also imported into the native Rust store. Detailed Python chunk diagnostics
are imported when their plan/model/time identify a matching manifest run; any
unmatched rows remain in the archived legacy state database. The original
Python project is left unchanged.

Add --json after the command name for versioned JSON output. Model entries are
experimental candidates until language-specific quality and hardware tests
qualify them. The Python CLI, TUI, and GUI remain the supported complete
workflow while the Rust implementation grows.


HOW A RUN WORKS
===============

  source files
      |  decode + resample to 16 kHz mono, join parts, denoise
      v
  prepared.wav  -------------------------------------------------+
      | VAD (energy or Silero)                                           |
      v                                                          |
  chunk plan -- context-padded, silence-aligned chunks           |
      | transcribe one chunk at a time (cached in SQLite)                 |
      v                                                          |
  raw segments -- overlap de-duplicated, rebased                 |
      | Persian normalize -> filter -> reflow -> (optional) LLM          |
      v                                                          |
  final transcript -- txt / srt / vtt / md / json / csv / docx    |
      +----------------------------------------------------------+

Every arrow is a checkpoint. The chunk loop is the one that matters for long
input: LECTURETRON writes results to state.sqlite3 after each chunk, so a
3-hour lecture that dies at chunk 240 resumes at chunk 241.

docs/architecture.txt holds the full design. docs/chunking.txt holds the
chunking rules.


MODEL CATALOG
=============

  +--------------------------+-----------+---------+--------+--------------+
  | id                       | family    | persian | window | fits in 4 GB |
  +--------------------------+-----------+---------+--------+--------------+
  | whisper-large-v3         | whisper   | strong  | 30 s   | int8         |
  +--------------------------+-----------+---------+--------+--------------+
  | whisper-large-v3-turbo   | whisper   | strong  | 30 s   | yes          |
  +--------------------------+-----------+---------+--------+--------------+
  | whisper-small            | whisper   | partial | 30 s   | yes          |
  +--------------------------+-----------+---------+--------+--------------+
  | nezamisafa-whisper-fa-v4 | nezami    | native  | 30 s   | unconfirmed  |
  +--------------------------+-----------+---------+--------+--------------+
  | vibevoice-asr            | vibevoice | strong  | 60 min | quantised    |
  +--------------------------+-----------+---------+--------+--------------+
  | qwen3-asr-1.7b           | qwen      | strong  | 20 min | via GGUF     |
  +--------------------------+-----------+---------+--------+--------------+
  | qwen3-asr-0.6b           | qwen      | strong  | 20 min | yes          |
  +--------------------------+-----------+---------+--------+--------------+
  | qwen3-asr-1.7b-persian   | qwen      | native  | 20 min | via GGUF     |
  +--------------------------+-----------+---------+--------+--------------+
  | llm-corrector            | llm       | strong  | n/a    | n/a          |
  +--------------------------+-----------+---------+--------+--------------+

  +--------------------------+-------------------------------+
  | id                       | state                         |
  +--------------------------+-------------------------------+
  | whisper-large-v3         | verified on GPU               |
  +--------------------------+-------------------------------+
  | whisper-large-v3-turbo   | verified on GPU, the default  |
  +--------------------------+-------------------------------+
  | whisper-small            | verified on GPU               |
  +--------------------------+-------------------------------+
  | nezamisafa-whisper-fa-v4 | needs the checkpoint id       |
  +--------------------------+-------------------------------+
  | vibevoice-asr            | implemented, not yet run      |
  +--------------------------+-------------------------------+
  | qwen3-asr-1.7b           | implemented, text path only   |
  +--------------------------+-------------------------------+
  | qwen3-asr-0.6b           | implemented                   |
  +--------------------------+-------------------------------+
  | qwen3-asr-1.7b-persian   | unverified community finetune |
  +--------------------------+-------------------------------+
  | llm-corrector            | implemented over HTTP         |
  +--------------------------+-------------------------------+

  lecturetron models          # the catalog
  lecturetron models --quant  # quantized variants and their sizes

QUANTIZED VARIANTS
==================

A model here means (checkpoint, runtime, quantization) rather than a name, and
--model takes id@variant:

  lecturetron run my-lecture --model qwen3-asr-1.7b@gguf-q6_k_xl
  lecturetron run my-lecture --profile gguf

Qwen3-ASR-1.7B takes about 3.4 GB as safetensors and about 1.4 GB as GGUF
Q6_K_XL, and that gap decides whether it fits on a 4 GB card. VibeVoice's 7B
weights fit only as NF4/int4, or through the official BitNet CPU build. The
declared sizes are estimates, and scripts/bench.py records the peak VRAM it
measures.

GGUF OVER HTTP
==============

GGUF is a delivery format rather than a model family. LECTURETRON ships one
transport and lets the runtime you already have load the weights:

  # lecturetron.toml
  [model]
  model_id = "qwen3-asr-1.7b"
  quantization = "gguf-q6_k_xl"
  runtime = "http"                        # auto | http
  base_url = "http://127.0.0.1:8080/v1"
  api_key_env = "OPENAI_API_KEY"          # optional

Anything implementing POST /v1/audio/transcriptions works: llama.cpp,
whisper.cpp, transcribe.cpp, parakeet.cpp, audio.cpp, crispasr, sherpa-onnx.
model_id maps to the model field on the wire, so one config drives a Qwen3 GGUF,
a VibeVoice GGUF or a Parakeet GGUF on whichever server you run. lecturetron
doctor pings the endpoint before you commit to a three-hour lecture.

The AMD and Vulkan route uses the same transport. See the AMD and Vulkan
section above.

Timestamps are optional. When the server returns text alone, LECTURETRON says so
and the exporter estimates word timings. Read docs/research/gguf-ecosystem.txt
and the GGUF server section of docs/configuration.txt.

LONG-FORM VERSUS CHUNKED
========================

The window belongs to the engine rather than to the config.

* 30 s engines (Whisper, Qwen3) get the silence-aligned chunk plan, context
  padding and overlap de-duplication.
* 60 min engines (VibeVoice) get a single chunk for a whole lecture: no seams,
  no merge, one speaker track. The planner reads the window from the model.

Persian quality also depends on hotwords. model.glossary_path feeds Whisper's
initial_prompt, VibeVoice's prompt= and the LLM corrector from one file.

docs/implementation-plan.txt holds the current state. docs/research/ holds the
per-engine findings. docs/review-2026-10-19.txt records the state of the
command layer and the TUI and the window, with the work it left open.
docs/audit-2026-10-20.txt holds the findings on the settings chain, the audio
stages and the Persian outputs, with the measurements that back them.

GPU NOTES ON WINDOWS
====================

The PyPI ctranslate2 wheel finds the GPU but cannot run without the CUDA
runtime DLLs. Install them once:

  pip install 'lecturetron[cuda-runtime]'    # nvidia-cublas-cu12 + cudnn

LECTURETRON puts them on the DLL search path. Device detection does not need
torch: CTranslate2 and ggml reach the GPU on a machine where torch is absent or
built against another CUDA version.


AMD AND VULKAN
==============

An AMD card with no ROCm reaches the GPU through the Vulkan build of
whisper.cpp, served over HTTP. LECTURETRON talks to it with the transport it
already ships, and the whisper.cpp response carries the word timings the
subtitle path needs.

Build the server with the Vulkan backend, or take the published image:

  cmake -B build -DGGML_VULKAN=1 -DCMAKE_BUILD_TYPE=Release
  cmake --build build -j$(nproc) --target whisper-server

  docker run --rm -it --device /dev/dri/renderD128 --device /dev/dri/card0 \
    -p 8080:8080 ghcr.io/ggml-org/whisper.cpp:main-vulkan \
    whisper-server --model /models/ggml-large-v3-turbo-q8_0.bin \
      --host 0.0.0.0 --port 8080 --request-path /v1 \
      --inference-path /audio/transcriptions

The two path flags put the server where LECTURETRON looks for it. Point the
config at it:

  # lecturetron.toml
  [model]
  model_id = "whisper-large-v3-turbo"
  runtime = "http"
  base_url = "http://127.0.0.1:8080/v1"

The server needs a Vulkan loader and a driver for the card. On Linux the Mesa
RADV driver provides that, and the container image installs it.

docs/research/amd-vulkan.txt holds the details, the three changes this tree
still needs, and the questions nobody has measured yet.

WHISPER FINETUNES
=================

faster-whisper loads CTranslate2 builds, which carry a model.bin. A plain
transformers checkpoint will not load. Convert one first:

  pip install 'lecturetron[convert]'                       # needs torch, CPU only
  lecturetron convert <finetune-repo> ./my-model-ct2 -q int8

The conversion runs on the CPU and takes a couple of minutes.
docs/research/nezamisafa.txt has the details.


PERSIAN SUPPORT
===============

The normalizer turns decoded text into readable text:

  >>> from lecturetron.postprocess import PersianNormalizer
  >>> PersianNormalizer().normalize("كــتاب هاي نـمي دانم، سال 2024")
  'کتاب‌های نمی‌دانم، سال ۲۰۲۴'

It unifies Arabic and Persian letter forms (ي ك ى ة أ إ), rebuilds ZWNJ from a
curated affix table, maps Arabic-Indic digits onto Persian ones, strips tatweel
and zero-width characters, repairs decoder stutter (مــوووود becomes مورد), removes
filler words and drops hallucinated non-speech tags. Each transform is idempotent
and the test suite asserts it. docs/persian.txt has the details.

The engines are compared against a hand-corrected reference with the character
error rate, which suits Persian because the word boundaries in a transcription
are noisy. The metric and the corpus format are in docs/evaluation.txt, and the
corpus is empty today, so no engine has been scored against a hand-corrected
reference yet.


CONFIGURATION
=============

Each layer overrides the one before it: defaults, then user config, project
config, environment, flags.

  lecturetron config init          # write a commented starter file
  lecturetron config show          # effective configuration
  lecturetron config set chunking.target_seconds 20
  lecturetron config set model.model_id whisper-large-v3-turbo
  LECTURETRON_MODEL__DEVICE=cuda lecturetron run my-project

A profile bundles the decisions that matter:

  +-----------+---------------------------------------------------+
  | profile   | for                                               |
  +-----------+---------------------------------------------------+
  | balanced  | single mid-range GPU                              |
  +-----------+---------------------------------------------------+
  | fast      | greedy decoding, short chunks, rough draft        |
  +-----------+---------------------------------------------------+
  | accurate  | wider beams, longer context, slowest              |
  +-----------+---------------------------------------------------+
  | tiny-vram | 4 GB cards: int8/fp16, one worker                 |
  +-----------+---------------------------------------------------+
  | cpu-only  | no GPU: small quantized model, several workers    |
  +-----------+---------------------------------------------------+
  | noisy     | aggressive denoise, permissive temperature ladder |
  +-----------+---------------------------------------------------+
  | persian   | Persian-first normalization                       |
  +-----------+---------------------------------------------------+
  | verbatim  | keep every filler and repetition                  |
  +-----------+---------------------------------------------------+


LAYOUT
======

  src/lecturetron/
    ops/           one function per command, shared by all three surfaces
    cli/           Typer commands + rich progress
    config/        settings tree, named profiles
    types/         Segment, Word, ChunkPlan, ModelSpec
    device.py      CUDA/VRAM detection and device resolution
    audio/         io, denoise, VAD, chunk planner
    backends/      one module per engine family, plus the registry
    transcribe/    request building, overlap merging
    postprocess/   Persian normalizer, cleanup, LLM correction
    export/        txt / srt / vtt / md / json / csv / docx
    pipeline/      project layout, SQLite state, the runner
    eval/          the character error rate, and the corpus it reads
    gui/           PyQt6 window: menus, dialogs, painted views, audio, threads
    tui/           Textual app: keys, palette, forms
  docs/
    architecture.txt  chunking.txt  persian.txt  configuration.txt
    evaluation.txt    gui-design-review.txt  roadmap.txt  adr/  research/
    audit-2026-10-05.txt  audit-2026-10-06.txt  review-2026-10-19.txt
    audit-2026-10-20.txt
  eval/            the corpus manifest, and the recordings it points at
  tests/


DEVELOPMENT
===========

  make dev           # install everything
  make test-fast     # skip gpu/slow/network
  make lint          # ruff check + format check
  make typecheck     # mypy
  make doctor        # environment report


LICENSE
=======

Apache-2.0. See LICENSE and NOTICE.

Model weights fall outside this license, and each catalog entry records its own
upstream license once the checkpoint is confirmed.
