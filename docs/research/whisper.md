# Whisper (large-v3 / turbo / small) via faster-whisper

**State: working and verified on hardware.** Installed: `faster-whisper` 1.2.1,
`ctranslate2` 4.8.2. Verified on an RTX 2050 (4 GB) / Windows and on CPU.

## What we load, and why it is not the obvious repo

| id | repo we load | upstream weights | license |
| --- | --- | --- | --- |
| `whisper-large-v3` | `Systran/faster-whisper-large-v3` | `openai/whisper-large-v3` | MIT build / Apache-2.0 weights |
| `whisper-large-v3-turbo` | `Systran/faster-whisper-turbo` | `openai/whisper-large-v3-turbo` | MIT / Apache-2.0 |
| `whisper-small` | `Systran/faster-whisper-small` | `openai/whisper-small` | MIT / Apache-2.0 |

**This is not a preference, it is a requirement.** faster-whisper is CTranslate2
under the hood, and CTranslate2 identifies weights by `model.bin`. The OpenAI
repos ship `model.safetensors`. Pointing the backend at `openai/whisper-small`
fails at inference time with:

```
RuntimeError: Unable to open file 'model.bin' in model '.../openai--whisper-small'
```

Verified live. See `tests/test_faster_whisper_facts.py`.

## Measured on this machine

| model | device | compute type | result |
| --- | --- | --- | --- |
| `tiny` | cpu | `int8` | 13.7 s audio in 1.2 s (11.1x realtime) |
| `small` | cuda | `int8_float16` | 13.7 s in 3.5 s (3.9x realtime, beam 5, cold model) |

Word timestamps, segment timestamps and `fa` language selection all work through
`lecturetron backends/whisper.py`.

## Verified API surface

Read out of the installed 1.2.1 signatures, not from memory:

| assumption | reality |
| --- | --- |
| `WhisperModel(..., download_root=...)` | correct |
| `transcribe(..., cuda_device_index=...)` | **does not exist.** It is `device_index`, on the *constructor*. Passing it raised `TypeError` at inference time |
| `offload_directory` / `offload_speed_ratio` | not accepted by `ctranslate2.models.Whisper`; its constructor has no `**kwargs` |
| `transcribe(..., max_vram=...)` | not accepted by `WhisperModel.transcribe`; `model.max_vram_gb` is rejected at load time with guidance instead |
| `model.detect_language()` | exists |
| hotwords | `transcribe(hotwords="a, b")` is **native** in 1.2.1, separate from `initial_prompt` |
| `avg_logprob` | a **log** probability, normally negative |

The `offload_folder` setting is for backends with an actual offload API, not
CTranslate2 Whisper. For a 4 GB card, choose an int8 compute type and shorter
chunks rather than attempting to pass a fictitious memory ceiling to `transcribe`.

## CUDA on Windows needs the NVIDIA pip wheels

The PyPI `ctranslate2` wheel finds the GPU but cannot run without the CUDA
runtime:

```
RuntimeError: Library cublas64_12.dll is not found or cannot be loaded
```

Fix, and it is now automatic:

```bash
pip install nvidia-cublas-cu12 nvidia-cudnn-cu12     # or: lecturetron[cuda-runtime]
```

`device.ensure_cuda_runtime_on_path()` adds the directories to the DLL search
path before the first CUDA call. It retains the `os.add_dll_directory` handles,
which matters: if they are garbage collected the path entries disappear and the
error comes back. Linux and macOS need nothing.

## Device detection must not require torch

`has_cuda()` used to mean "torch sees a GPU", which made `--device cuda` fail on
a machine that runs faster-whisper perfectly well — torch and CTranslate2 often
ship mismatched CUDA versions, so plenty of machines can use one without the
other. `device.cuda_runtimes()` now reports whichever runtimes are actually
capable (`torch`, `ctranslate2`), and `_cuda_device()` falls back to
`nvidia-smi` for the name and VRAM when torch is absent.

## PyAV 19 breaks path decoding

`faster_whisper.audio.decode_audio` calls `av.open(..., metadata_errors="ignore")`,
which PyAV 19 removed. So `model.transcribe("file.wav")` raises:

```
TypeError: open() got an unexpected keyword argument 'metadata_errors'
```

Our backend always passes a decoded `numpy` array, so we are unaffected. Pin
`av<14` if you want path decoding to work.

## Long-form behaviour

The card recommends `chunk_length_s=30` for large-v3 and describes a "chunked"
algorithm that splits with a small overlap and stitches at the boundaries. That
is our planner, except ours cuts in silence and de-duplicates with a
Persian-aware match. No change needed.

Also documented by the vendor and handled by our post-process: hallucination and
repetition loops. `transcribe(hallucination_silence_threshold=...)` exists if we
want a second lever.

## Persian

`fa` is in the card's language list. Quality is "strong" but not specialised;
this is exactly what the Nezamisafa finetune is for.
