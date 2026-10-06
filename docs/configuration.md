# Configuration

Five layers. Later wins.

1. dataclass defaults (`config/settings.py`)
2. user config: `<platformdirs user_config>/lecturetron/config.toml`
3. project config: `<project>/lecturetron.toml`
4. environment: `LECTURETRON_<SECTION>__<FIELD>`
5. CLI flags

```bash
lecturetron config path      # where things live
lecturetron config init      # write a commented starter file
lecturetron config show      # effective configuration as JSON
lecturetron config get chunking.target_seconds
lecturetron config set chunking.target_seconds 20
lecturetron config env       # env overrides in effect
```

## Environment variables

Section and field are separated by a double underscore:

```bash
LECTURETRON_MODEL__DEVICE=cuda        lecturetron run my-lecture
LECTURETRON_MODEL__QUANTIZATION=int8  lecturetron run my-lecture
LECTURETRON_CHUNKING__TARGET_SECONDS=20
LECTURETRON_RUNTIME__USE_CACHE=false
LECTURETRON_DENOISE__METHOD=noisereduce
```

Values are coerced: `true/false/yes/no/on/off`, `null/none` (empty), numbers, else
a string.

## `[paths]`

| Key | Default | Meaning |
| --- | --- | --- |
| `data_dir` | platformdirs user data | projects and model snapshots live here |
| `cache_dir` | platformdirs user cache | temporary artefacts |
| `config_dir` | platformdirs user config | config file location |
| `projects_dirname` | `projects` | subdirectory of `data_dir` |
| `models_dirname` | `models` | HF download root inside `data_dir` |
| `tmp_dirname` | `tmp` | scratch space inside `cache_dir` |

`projects_dir`, `models_dir` and `tmp_dir` are derived — you cannot set them
directly. Point the project root somewhere else by setting `data_dir` or
`projects_dirname`.

## `[audio]`

| Key | Default | Meaning |
| --- | --- | --- |
| `target_sample_rate` | `16000` | what the models expect |
| `channels` | `1` | mono everywhere |
| `ffmpeg_binary` / `ffprobe_binary` | `ffmpeg` / `ffprobe` | override for custom installs |
| `keep_wav` | `true` | keep `prepared.wav` |
| `wav_subtype` | `PCM_16` | `PCM_16`, `PCM_24`, `FLOAT` |
| `peak_guard` | `0.98` | clip ceiling after gain staging |

## `[denoise]`

| Key | Default | Meaning |
| --- | --- | --- |
| `enabled` | `true` | master switch |
| `method` | `spectral_gate` | `none` \| `spectral_gate` \| `noisereduce` \| `afftdn` |
| `highpass_hz` | `65.0` | removes HVAC rumble and handling noise |
| `lowpass_hz` | `null` | optional low cut |
| `preemphasis` | `0.97` | first-order HF boost; classic ASR front-end step |
| `spectral_floor` | `0.06` | bins below `floor × noise` are attenuated |
| `noise_percentile` | `15.0` | percentile of frames used for the noise profile |
| `noise_sample_seconds` | `1.5` | how much audio is profiled for noise |
| `loudness` | `rms` | `none` \| `peak` \| `rms` \| `ebu` |
| `target_dbfs` | `-20.0` | loudness target |
| `max_gain_db` | `18.0` | gain clamp, protects quiet recordings from noise blow-up |
| `noise_reduction_strength` | `0.8` | gate exponent |

`--no-denoise` on `run` sets `enabled=false, method="none"` and is the A/B switch
when you want to hear the difference.

## `[chunking]`

| Key | Default | Meaning |
| --- | --- | --- |
| `target_seconds` | `30.0` | goal length of a core |
| `min_seconds` | `8.0` | lower bound for splitting |
| `max_seconds` | `45.0` | hard cap; must not exceed the model's window |
| `context_before` / `context_after` | `2.0` / `2.0` | acoustic padding, creates the merge overlap |
| `max_gap_seconds` | `6.0` | longest silence kept inside a chunk |
| `align_to_silence` | `true` | prefer cuts between words |
| `keep_silence_chunks` | `false` | also transcribe long silences |
| `overlap_dedup_tokens` | `24` | max tokens matched when removing the seam |
| `parallel_chunks` | `1` | workers; >1 only helps on CPU |

Constraints enforced at load: `min_seconds <= target_seconds <= max_seconds`.

### `[chunking.vad]`

| Key | Default | Meaning |
| --- | --- | --- |
| `backend` | `energy` | `energy` \| `silero` \| `none` |
| `threshold` | `0.5` | silero only |
| `min_speech_ms` | `250` | discard shorter blips |
| `min_silence_ms` | `300` | gap needed to close a region |
| `speech_pad_ms` | `200` | padding around each region |
| `max_speech_s` | `29.0` | hard split of long speech runs |
| `window_ms` | `30` | energy frame size |
| `energy_floor_db` | `-45.0` | absolute noise floor |
| `energy_rel_db` | `8.0` | dB below the peak to call silence |

## `[model]`

| Key | Default | Meaning |
| --- | --- | --- |
| `model_id` | `whisper-large-v3-turbo` | catalog id (see `lecturetron models`) |
| `backend` | `auto` | family shortcut (`whisper`, `nezamisafa`, …) |
| `quantization` | `auto` | `none` \| `int8` \| `int8_float16` \| `float16` |
| `device` | `auto` | `auto` \| `cuda` \| `cpu` |
| `dtype` | `auto` | `float32` \| `float16` \| `bfloat16` |
| `batch_size` | `1` | raise only with VRAM headroom |
| `beam_size` / `best_of` | `5` | `1` for greedy decoding on small GPUs |
| `temperature` | `0.0` | 0 = greedy |
| `fallback_temperatures` | `0.0 … 1.0` | ladder used on failure |
| `condition_on_previous_text` | `false` | off: prevents repetition loops on long input |
| `word_timestamps` | `true` | required for subtitles and merge quality |
| `vad_filter` | `true` | backend-side VAD |
| `language` | `fa` | `null` for auto-detect |
| `task` | `transcribe` | `translate` only makes sense for English |
| `offload_folder` | `null` | CPU offload on supported backends (VibeVoice); CTranslate2 Whisper rejects it |
| `max_vram_gb` | `null` | requested VRAM ceiling; CTranslate2 Whisper cannot enforce it and rejects it (use `int8` and shorter chunks) |
| `retries` | `2` | attempts per chunk |
| `retry_backoff_s` | `5.0` | delay between attempts |
| `runtime` | `auto` | `auto` \| `http` — see below |
| `base_url` | `http://127.0.0.1:8080/v1` | ASR server root, only read when `runtime = "http"` |
| `api_key_env` | `null` | name of an env var holding the bearer token |

### Talking to a GGUF server instead of loading weights in-process

GGUF is a delivery format, not a model family. `llama.cpp`, `whisper.cpp`,
`transcribe.cpp` and friends each expose a checkpoint over HTTP, so LECTURETRON
does not need a bespoke loader per runtime — it needs one transport.

Set `runtime = "http"` and point `base_url` at any server that implements
`POST /v1/audio/transcriptions`:

```toml
[model]
model_id = "qwen3-asr-1.7b"
runtime = "http"
base_url = "http://127.0.0.1:8080/v1"
api_key_env = "OPENAI_API_KEY"   # optional; the server may not need one
```

`model_id` and `quantization` are then purely a *name* passed through to the
server as the `model` field, so any catalog entry works against any runtime:

```bash
lecturetron run cs101 --model qwen3-asr-1.7b@gguf-q6_k_xl
# with model.runtime = "http" in the config
```

What the transport sends: a 16 kHz mono WAV as multipart form data, plus
`language`, `task`, `temperature`, `prompt`, and the hotwords. It asks for
`response_format=verbose_json` and accepts `segments`, `chunks`, `results`, or a
bare `text`. **Timestamps are optional** — if the server returns text only, the
transport says so and the exporter estimates timings. `doctor` pings
`<base_url>/models` and reports reachability when `runtime = "http"`.

Failures are split by whether a retry could help: a `4xx`, an error object in a
`200` body, or a missing `base_url` raise `NonRetryableError` and cost exactly
one request; `5xx`, timeouts and dead sockets stay retryable.

## `[llm]`

| Key | Default | Meaning |
| --- | --- | --- |
| `enabled` | `false` | |
| `role` | `none` | `none` \| `corrector` \| `multimodal` |
| `base_url` | `http://127.0.0.1:8080/v1` | any OpenAI-compatible server |
| `model` | `null` | required when enabled |
| `api_key_env` | `LECTURETRON_LLM_API_KEY` | env var holding the key |
| `temperature` | `0.1` | low: correction, not rewriting |
| `max_context_chars` | `24000` | block size before overlap |
| `chunk_overlap_sentences` | `1` | sentences repeated between blocks |
| `preserve_word_timestamps` | `true` | discard corrections that cannot be re-aligned |
| `glossary_path` | `null` | one term per line, `#` comments |

## `[postprocess]`

| Key | Default | Meaning |
| --- | --- | --- |
| `enabled` | `true` | master switch (`--raw` disables) |
| `persian_normalize` | `true` | punctuation localisation |
| `persian_digits` | `true` | Arabic-Indic → Persian |
| `fix_half_space` | `true` | ZWNJ repair |
| `strip_tatweel` | `true` | kashida removal |
| `normalize_arabic_letters` | `true` | `ي ك ى ة أ إ` → Persian |
| `remove_fillers` | `true` | plus `filler_words` |
| `collapse_repeats` | `true` | decoder stutter |
| `max_word_repeat` | `3` | stutter threshold |
| `drop_bracket_noise` | `true` | |
| `drop_music_tags` / `music_tag_patterns` | `true` | `[Music]`, `(موسیقی)`, … |
| `drop_hallucinations` / `hallucination_patterns` | `true` | punctuation-only, bracketed noise |
| `min_segment_chars` | `1` | drop shorter segments |
| `sentence_split` | `true` | reflow into sentences |
| `sentence_max_chars` | `180` | reflow target |

## `[export]`

| Key | Default | Meaning |
| --- | --- | --- |
| `default_formats` | `txt,srt,vtt,md,json` | `--formats` overrides |
| `max_chars_per_line` | `42` | subtitle line width |
| `max_lines_per_caption` | `2` | |
| `min_caption_duration_s` | `0.8` | avoids unreadable flashes |
| `gap_s` | `0.0` | gap between cues |

## `[runtime]`

| Key | Default | Meaning |
| --- | --- | --- |
| `jobs` | `1` | projects processed at once |
| `log_level` | `INFO` | |
| `resume` | `true` | reuse cached chunks |
| `use_cache` | `true` | `--no-cache` forces recomputation |
| `keep_chunks` | `false` | write per-chunk wavs (`--keep-chunks`) |
| `checkpoint_every` | `1` | chunks per SQLite commit |
| `progress` | `true` | rich live display |

## Per-project config

`<project>/lecturetron.toml` uses the same schema and overrides the user file.
Use it to pin a model for a course and vary chunking per lecture:

```toml
# <projects>/cs101-week-3/lecturetron.toml
[model]
model_id = "nezamisafa-whisper-fa-v4"
language = "fa"

[chunking]
target_seconds = 45.0
max_seconds = 60.0

[denoise]
method = "spectral_gate"
max_gain_db = 22.0
```

Audio preparation, chunk planning and model decoding settings invalidate the
chunk cache. Post-processing, LLM correction, seam-merging and concurrency
settings are applied after cached chunks are loaded, so changing those reruns
only the affected downstream stages.

## Profiles

A profile is a named bundle of overrides; `--profile` applies it before CLI flags.

| Profile | Use when |
| --- | --- |
| `balanced` | single mid-range GPU, good defaults |
| `fast` | first draft: greedy decoding, 20 s chunks |
| `accurate` | final version: beam 8, 45 s chunks, more context |
| `tiny-vram` | 4 GB GPU: `int8_float16`, batch 1, one worker |
| `cpu-only` | no GPU: small quantized model, 4 workers |
| `noisy` | bad recording: heavy denoise, silero VAD, full temperature ladder |
| `persian` | Persian-first normalization |
| `verbatim` | legal/verbatim: keep fillers and repetitions |

Combine with flags: `--profile accurate --chunk-seconds 30 --beam-size 5`.
