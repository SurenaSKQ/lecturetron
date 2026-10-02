# LLM corrector (post-processing)

**State: working.** `src/lecturetron/postprocess/llm.py` implements a text-only
corrector and a multimodal corrector over any OpenAI-compatible HTTP endpoint.

This is not an ASR engine: it never produces a transcript from audio on its own.
It refines one.

## Supported endpoints

The client is `POST {base_url}/chat/completions` with the standard JSON body, so it
works with:

| server | base_url | notes |
| --- | --- | --- |
| llama.cpp `llama-server` | `http://127.0.0.1:8080/v1` | `--host 127.0.0.1 --port 8080` |
| vLLM | `http://127.0.0.1:8000/v1` | |
| Ollama | `http://127.0.0.1:11434/v1` | OpenAI-compatible mode |
| LM Studio | `http://127.0.0.1:1234/v1` | |
| hosted providers | `https://…/v1` | set `api_key_env` |

Fully local is the intended setup: an ASR model plus a 7 B instruct model fits
comfortably in 4 GB when quantised, though not at the same time as a large ASR
model — run the corrector as a second pass, which is what happens anyway.

## Configuration

```bash
lecturetron config set llm.enabled true
lecturetron config set llm.role corrector        # or multimodal
lecturetron config set llm.base_url http://127.0.0.1:8080/v1
lecturetron config set llm.model qwen2.5-7b-instruct
lecturetron config set llm.glossary_path ~/terms.txt
```

The API key is read from the environment variable named by `api_key_env`
(default `LECTURETRON_LLM_API_KEY`) and is never written to disk.

## What the corrector is told to do

`GLOSSARY_PROMPT` (Persian) and `_TEXT_ONLY_PROMPT` (English) both say the same
things: fix orthography and ZWNJ, use Persian digits, unify punctuation, remove
fillers and non-meaningful repetition, **do not change meaning, numbers, names or
technical terms**, do not add anything, mark unintelligible parts. The language is
chosen from the script of the draft, not from configuration.

## Timing preservation

This is the part that is easy to get wrong. `realign_segments()`:

1. Flattens the original word timings.
2. Walks the corrected tokens with a two-pointer match on `compare_key()` (the
   Persian/Arabic-aware normalisation from `transcribe/merge.py`), with a
   3-character-prefix fallback for clitics.
3. Unmatched corrected tokens inherit the timing of the previous match.
4. Regroups into segments on > 0.9 s gaps.

If fewer than **55 %** of tokens align, the correction is thrown away and the ASR
draft is kept, and the reason is logged. `PostProcessResult.llm_alignment` records
the ratio in `final.json`.

## Glossary

One term per line, `#` for comments:

```
# ~/terms.txt
همبستگی
نیم‌فاصله
CTransform2
پیکربندی
```

This is where most of the accuracy comes from on academic Persian: course jargon,
proper nouns and local terminology are what a general model gets wrong.

## Multimodal role

`MultimodalCorrector` sends `{"type": "input_audio", "input_audio": {"data": <base64 wav>, "format": "wav"}}`
followed by the draft text, and asks for corrected text only. Blocks come from
`PipelineRunner._audio_blocks` (currently the first 64 segments — raise that limit
if you use this role).

Requires a server that accepts audio input. llama.cpp and vLLM do for
audio-capable checkpoints; plain text endpoints will error, which the pipeline
catches and degrades to the text-only role.

## Cost and failure behaviour

- `request_timeout_s=120`, `max_retries=3`.
- Any failure — connection refused, timeout, empty reply, weak alignment —
  falls back to the un-corrected draft and logs a warning. The run still
  succeeds. **Correction is best-effort, never a hard dependency.**

## Questions to settle later

- Streaming responses for long blocks (not needed at 24 k chars).
- A "diff report" mode that shows what the LLM changed, for review before
  accepting.
- Whether to run the corrector per-chunk (parallel) or on the whole transcript.