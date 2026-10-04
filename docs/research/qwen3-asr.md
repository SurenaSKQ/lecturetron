# Qwen3-ASR

**State: implemented** in `src/lecturetron/backends/qwen3.py`, against the official
`qwen-asr` package. Upstream material:
`docs/research/models_and_usage_guides/Qwen3-ASR-1.7B/README.md`.

## Checkpoints

| model | repo | notes |
| --- | --- | --- |
| 1.7B | `Qwen/Qwen3-ASR-1.7B` | ~3.4 GB bf16 |
| 1.7B (HF port) | `Qwen/Qwen3-ASR-1.7B-hf` | `library_name: transformers` |
| 0.6B | `Qwen/Qwen3-ASR-0.6B` | ~1.2 GB bf16, fits 4 GB |
| 0.6B (HF port) | `Qwen/Qwen3-ASR-0.6B-hf` | |
| Forced aligner | `Qwen/Qwen3-ForcedAligner-0.6B` | **not Persian** |
| GGUF 1.7B | `ggml-org/Qwen3-ASR-1.7B-GGUF` | Q6_K_XL ≈ 1.4 GB |
| GGUF 0.6B | `handy-computer/Qwen3-ASR-0.6B-gguf`, `OpenVoiceOS/qwen3-asr-0.6b-q4-k-m` | |
| ONNX int8 0.6B | `csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25` | |
| MLX 4/5/6/8-bit | `mlx-community/Qwen3-ASR-{0.6B,1.7B}-*` | Apple Silicon |
| Persian finetune | `Neurai/Qwen3-ASR-1.7B-Persian` | community, unverified |

License Apache-2.0 throughout (per the Hub API).

## API

```python
from qwen_asr import Qwen3ASRModel

model = Qwen3ASRModel.from_pretrained(
    "Qwen/Qwen3-ASR-1.7B",
    dtype=torch.bfloat16,
    device_map="cuda:0",
    max_inference_batch_size=32,
    max_new_tokens=256,
)
results = model.transcribe(audio=..., language=None, return_time_stamps=True)
results[0].language, results[0].text, results[0].time_stamps
```

Audio input accepts a path, URL, base64 or `(np.ndarray, sr)`. 16 kHz.

## The two facts that shaped the implementation

### 1. `max_new_tokens` must scale with audio length

The card uses 256 for a short clip and 4096 for long audio. A constant truncates
a 30 s chunk mid-sentence. Hence `ModelConfig.tokens_per_second` (default 8) and
`ModelConfig.decode_budget(seconds)`, applied per chunk by
`transcribe/request.py`.

### 2. Timestamps need a second model, and it does not cover Persian

`Qwen3-ForcedAligner-0.6B` is the only timestamp source. Its language list is
`zh, en, yue, fr, de, it, ja, ko, pt, ru, es` — **11 languages, no Persian.**

So for a Persian lecture Qwen3 can produce text but not timings. The backend
therefore:

- loads the aligner only when `aligner_supports(language)` (`ALIGNER_LANGUAGES`
  in `backends/qwen3.py`),
- logs a warning explaining that output will be text-only,
- returns a single timestamp-free segment, so nothing downstream pretends to
  have subtitle data.

Consequence: **Qwen3 is not a drop-in replacement for Whisper in this project.**
Export txt/md/json on that path; get subtitles from Whisper or VibeVoice. The
`qwen-fa-text` profile exists so this is easy to select deliberately.

The aligner also caps at 5 minutes per call and returns word *or* character level
depending on `language`.

## Quantization

The GGUF route is what makes the 1.7B model reachable on 4 GB:
`gguf-org` publishes Q6_K_XL and smaller k-quants, ~1.4 GB against 3.4 GB of
safetensors. The runtime is `llama.cpp`; the 0.6B GGUFs are published for
`transcribe.cpp`.

**Runtime API not yet verified.** Until someone runs one of these GGUFs and
confirms the audio-input path, `--quantization gguf-q6_k_xl` resolves and reports
its repo but the `qwen-asr` backend cannot load it. See slice 12 of
`docs/implementation-plan.md`.

## Other facts

- Streaming is **vLLM-only**, and does not support batching or timestamps.
- `max_inference_batch_size` is the OOM knob; smaller values help.
- Language is passed as a *name* (`"Persian"`), or `None` to auto-detect.
  `QwenASRBackend._map_language` handles the mapping.
- Outputs carry built-in punctuation and capitalisation.
- Long audio is supported natively; `long_form=True`, `max_audio_seconds=1200`.

## Benchmark note

The card's public WER table does not break out Persian, so we cannot cite a
number for our target language. Measure it locally against a hand-corrected
reference with `scripts/bench.py` (CER).