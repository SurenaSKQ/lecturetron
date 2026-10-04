# Implementation plan

Status: **active**. Written after reviewing the upstream model cards in
`docs/research/models_and_usage_guides/` and the Hugging Face Hub.

## 1. What the research established

Verified against upstream docs and the Hub API on 2026-10.04.

### VibeVoice-ASR (MIT, `microsoft/*`)

| Fact | Consequence for us |
| --- | --- |
| `microsoft/VibeVoice-ASR-HF`, class `VibeVoiceAsrForConditionalGeneration`, `transformers>=5.3.0` | a normal `transformers` backend, no custom code |
| Output parses to `{"Start", "End", "Speaker", "Content"}` | **already our `Segment` shape** — no alignment, no diarization dependency |
| 60 min in one pass, 64K context, 24 kHz audio | `native_sample_rate = 24000`, `max_audio_seconds = 3600`, `long_form = True` |
| `generate(tokenizer_chunk_size=...)`, multiple of 3200 | our OOM escape hatch; default 1440000 (60 s) is far too large for 4 GB |
| `apply_transcription_request(prompt=...)` is the hotwords channel | our glossary becomes an *ASR-level* input, not just an LLM one |
| vLLM plugin exposes OpenAI-compatible `/v1/chat/completions` + hotwords | a second transport for the same backend |
| `microsoft/VibeVoice-ASR-Streaming-7B` exists | candidate for the streaming path |
| `microsoft/VibeVoice-ASR-BitNet` (ggml, "cpu-inference") | official CPU path; 7B is otherwise out of reach on 4 GB |

### Qwen3-ASR (Apache-2.0, `Qwen/*`, package `qwen-asr` 0.0.6)

| Fact | Consequence for us |
| --- | --- |
| `Qwen3ASRModel.from_pretrained(...).transcribe(audio=..., language=..., return_time_stamps=True)` | plain backend |
| Timestamps need a **second model**, `Qwen/Qwen3-ForcedAligner-0.6B` | doubles VRAM for the timestamp feature |
| The aligner covers 11 languages and **not Persian** | **Qwen3 cannot time Persian.** Text-only exports, or a separate aligner |
| `max_new_tokens` must scale with audio length (256 → 4096) | derived from chunk duration, not a constant |
| `max_inference_batch_size` trades throughput for OOM headroom | our `model.batch_size` |
| `Qwen/Qwen3-ASR-{1.7B,0.6B}-hf` are the transformers-native ports | choose per stack |

### Whisper large-v3 (Apache-2.0 per the card — I had recorded MIT)

- `chunk_length_s=30` is optimal for large-v3. Its "chunked" long-form algorithm
  splits with a small overlap and stitches — our planner does the same, but cuts
  in silence and de-duplicates with a Persian-aware match. **No change needed.**
- Card documents hallucination and repetition-loop failure modes. Our
  post-process stage is justified by the vendor's own caveat.

## 2. Quantization is a first-class axis

The user is right that footprints can be far smaller than the safetensors file.
The Hub shows this is broader than one model:

| model | quantized variant | runtime | notes |
| --- | --- | --- | --- |
| `Qwen/Qwen3-ASR-1.7B` | `ggml-org/Qwen3-ASR-1.7B-GGUF` | llama.cpp / GGUF | includes Q6_K_XL and smaller k-quants |
| `Qwen/Qwen3-ASR-0.6B` | `handy-computer/Qwen3-ASR-0.6B-gguf` | `transcribe.cpp` | 143k downloads; `fa` in tags |
| `Qwen/Qwen3-ASR-0.6B` | `OpenVoiceOS/qwen3-asr-0.6b-q4-k-m` | GGUF | `fa` in tags |
| `Qwen/Qwen3-ASR-0.6B` | `csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-…` | sherpa-onnx | int8 |
| `microsoft/VibeVoice-ASR` | `microsoft/VibeVoice-ASR-BitNet` | ggml/GGUF | official, CPU-first |
| `microsoft/VibeVoice-ASR-HF` | `Dubedo/VibeVoice-ASR-HF-NF4`, `-INT8` | transformers + bitsandbytes | 4-bit ≈ fits 4 GB with offload |
| `microsoft/VibeVoice-ASR` | `lemuriandezapada/VibeVoice-ASR-awq-int4`, `-gptq-int4` | transformers | |

Design decision: **a model is (checkpoint, runtime, quantization), not just a
name.** So `ModelSpec` grows a `quantizations: tuple[QuantSpec, ...]` table, and
`--model` may be given as `id@quant` (e.g. `qwen3-asr-1.7b@gguf-q6_k_xl`). The CLI
resolves that to a concrete `(repo, runtime, expected footprint)` before
anything is downloaded, and `doctor` can print the whole table.

Every `approx_weights_gb` is an **estimate to be measured**, not a fact from the
Hub. `scripts/bench.py` records the real peak VRAM so the numbers stop being
guesses.

## 3. Revised VRAM picture (RTX 2050, 4 GB)

| engine | variant | weights | verdict |
| --- | --- | --- | --- |
| `whisper-large-v3-turbo` | ct2 int8_float16 | ~0.8 GB | default workhorse |
| `whisper-large-v3` | ct2 int8 | ~1.6 GB | fits, `beam_size=1` |
| `qwen3-asr-0.6b` | safetensors bf16 | ~1.2 GB | fits |
| `qwen3-asr-1.7b` | GGUF Q6_K_XL | ~1.4 GB | **fits** — was 3.4 GB |
| `qwen3-asr-0.6b` + forced aligner | bf16 ×2 | ~2.4 GB | fits, but no Persian timing |
| `vibevoice-asr` 7B | NF4 + offload | ~3.5 GB | tight; `tokenizer_chunk_size` must shrink |
| `vibevoice-asr` 7B | BitNet | n/a | CPU path |

This inverts the earlier conclusion: Qwen3-ASR-1.7B **is** reachable on this card
via GGUF, and VibeVoice is reachable only via quantisation or CPU.

## 4. Code changes, in order

### Slice 1 — facts and the quantization axis (this pass)

1. `types/model.py`
   - `QuantSpec` + `ModelSpec.quantizations`, `native_sample_rate`,
     `long_form`, `diarization`, `supports_hotwords`.
   - Correct the Whisper licenses to `apache-2.0`.
   - Fill the confirmed VibeVoice and Qwen entries.
   - Add `qwen3-asr-0.6b` and record `Neurai/Qwen3-ASR-1.7B-Persian` as a
     Persian-candidate, pending verification.
2. `config/settings.py`
   - `model.quantization` accepts a variant id or `auto`.
   - `model.hotwords` / `model.glossary_path` promoted out of `[llm]` so every
     backend can use them.
   - `model.max_new_tokens_per_second` for length-proportional decode budgets.
3. `config/profiles.py` — a `gguf` profile and a `qwen-fa-text` profile.
4. `backends/registry.py` — `id@quant` resolution.

### Slice 2 — per-backend windowing and hotwords

5. `backends/base.py` — `BackendCapabilities.native_sample_rate`,
   `supports_hotwords`; `ASRBackend.sample_rate`; `TranscribeRequest.hotwords`.
6. `audio/plan.py` — the planner takes the backend's `max_audio_seconds` as a
   ceiling and emits a **single chunk** when the backend can take the whole
   lecture (`long_form`). This is what makes VibeVoice's 60-minute window
   usable and it is the difference between one pass and 120 chunks.
7. `pipeline/runner.py` — resolve the backend *before* planning, pass its ceiling
   and sample rate into the planner, resample per chunk.
8. `transcribe/request.py` — build hotwords from the glossary, derive
   `max_new_tokens` from chunk duration.

### Slice 3 — real backends

9. ~~**Whisper**~~ **DONE.** `faster-whisper` 1.2.1 + CTranslate2 4.8.2
   installed and verified on the GPU. Findings in
   `docs/research/whisper.md`; the facts are pinned by
   `tests/test_faster_whisper_facts.py`:
   - Whisper repos must be **CTranslate2 builds** (`Systran/faster-whisper-*`),
     not the OpenAI safetensors repos. Catalog repointed.
   - `transcribe()` has no `cuda_device_index`; `device_index` is a constructor
     argument. Passing it raised `TypeError` at inference time.
   - `hotwords=` is native in 1.2.1, separate from `initial_prompt`.
   - `avg_logprob` is a log probability and is negative; it cannot go into
     `Segment.confidence` unconverted.
   - Windows CUDA needs the NVIDIA pip wheels; `device.py` now puts them on the
     DLL path automatically.
   - Device detection must not require torch: CTranslate2 can use the GPU with no
     torch installed, and often does not have a matching torch build.
   - `lecturetron convert` implemented: wraps `TransformersConverter` so a
     Whisper **finetune** can be turned into something faster-whisper can load.
10. ~~**VibeVoice**~~ **DONE** (`backends/vibevoice.py`). Its parsed output is
    already our `Segment`, so this was mostly the capability negotiation:
    `long_form` (single chunk for a whole lecture), `native_sample_rate=24000`,
    diarization, hotwords -> `prompt=`, and `tokenizer_chunk_size` arithmetic
    against the 3200 hop length. Two consequences found while writing it: the
    engine gives **utterance-level timings only**, so the catalog no longer claims
    word timestamps and the exporter estimates word boundaries by character count
    (flagged as estimated); and `bfloat16` is used on CUDA rather than fp16
    because a 60K context makes fp16 exposure questionable. Unverified: the
    transcription call itself, since 7B does not fit a 4 GB card.
11. ~~**Qwen3**~~ **DONE** (text path); the forced-aligner path for its 11
    languages still needs a run.
12. ~~**GGUF runtime**~~ **DONE, runtime-agnostically** (`backends/http_asr.py`).
    The original plan assumed one GGUF loader per model family, which was wrong:
    GGUF is a *delivery format*, and the runtimes that read it (`llama.cpp`,
    `whisper.cpp`, `transcribe.cpp`, `parakeet.cpp`, `audio.cpp`, `crispasr`,
    `sherpa-onnx` — see `docs/research/gguf-ecosystem.md`) all serve checkpoints
    over HTTP. So the slice became **one transport, any runtime**:
    - `model.runtime = "http"` plus `model.base_url` routes *any* catalog variant
      through `POST /v1/audio/transcriptions`. `model_id`/`quantization` become the
      name sent as the `model` field, so the same config works for a Qwen3 GGUF,
      a VibeVoice GGUF, or a Parakeet GGUF on different servers.
    - Responds to text-only (`no-timestamps` flagged), `segments`, `chunks`, and
      `results`, with optional word timings.
    - `doctor` probes `<base_url>/models`, so a dead server is visible before a
      three-hour lecture starts.
    - Added `NonRetryableError` so a `4xx` or an error object in a `200` body costs
      one request instead of three. `5xx` and dead sockets stay retryable.
    - `tests/test_http_asr.py` drives a real local `HTTPServer`, so this path is
      covered without weights. Remaining unknown: which runtimes actually accept
      multipart WAV and return usable timings, and whether hotwords survive the
      wire. Catalog additions for `cstr/vibevoice-asr-GGUF` and
      `cstr/vibevoice-asr-streaming-1.5b-GGUF` are declared but **unverified
    against their servers**.

### Slice 4 — safety nets for generative long-form ASR

13. Repetition-loop detector. VibeVoice ships a `test_api_auto_recover.py`
    specifically for this, so it is a known failure mode, not a hypothetical.
    `postprocess/persian.py::collapse_repeats` cleans up after the fact; we need a
    *detector* that flags a chunk so the runner can retry it with a smaller
    `tokenizer_chunk_size` or a temperature bump.

## 5. Still blocked on documentation

| engine | what is needed |
| --- | --- |
| `Audio8-ASR-Infinite` | **dropped for now** — spec'd from the model card, but zh+en only and no documented timestamps. See `docs/research/audio8.md`. |
| Persian Whisper finetune | the exact repo id (`whisper-persian-v4/`) |

## 6. Non-goals

- Training or fine-tuning. We consume checkpoints.
- A hosted "model marketplace". The quantization table is a lookup, not a search.