# Persian (Farsi) support

Persian is a first-class target, not an afterthought. ASR output for Persian has
specific, predictable defects, and fixing them deterministically is worth more
than a larger model.

```python
>>> from lecturetron.postprocess import PersianNormalizer
>>> PersianNormalizer().normalize("كــتاب هاي نـمي دانم ، سال 2024")
'کتاب‌های نمی‌دانم، سال ۲۰۲۴'
```

## What the normalizer does

`postprocess/persian.py`, in order:

| Step | Example in → out |
| --- | --- |
| NFC normalization | decomposed alef + hamza → composed |
| tatweel removal | `مــدرسه` → `مدرسه` |
| Arabic → Persian letters | `كتاب` → `کتاب`, `ي` → `ی`, `ة` → `ه`, `أ` → `ا` |
| Persian digits | `2024` → `۲۰۲۴`, `٢٠٢٤` → `۲۰۲۴` |
| invisible character removal | zero-width, bidi controls, `﻿` |
| diacritic stripping | `مُحَمَّد` → `محمد` |
| stutter collapse | `موووود` → `مود`, `خوب خوب خوب خوب` → `خوب` |
| filler removal | `یه`, `اممم`, `اِ` |
| punctuation localisation | `,` → `،`, `?` → `؟`, `;` → `؛`, `...` → `…` |
| ZWNJ repair | `میرود` → `می‌رود`, `کتابها` → `کتاب‌ها` |
| whitespace collapse | multiple spaces, space before punctuation |

Every transform is **idempotent** — `normalize(normalize(x)) == normalize(x)` —
and the test suite asserts it on a set of adversarial samples.

## The ZWNJ problem

نیم‌فاصله is invisible, so models get it wrong in both directions: dropping it
(`می رود`, `کتاب ها`) or inventing it. Since it is semantically meaningful in
Persian orthography, `fix_half_space_text` rebuilds it per token:

**prefixes joined with ZWNJ**: `می`, `نمی`, `همی`, `بی`, `نم`
**suffixes joined with ZWNJ**: `های`, `ها`, `تر`, `تری`, `ای`, `ام`, `ات`, `اش`, `مان`, `تان`, `شان`

Tokens whose predecessor is a particle that keeps a space (`و`, `یا`, `که`, `را`,
`با`, `از`, `تا`, `بر`, `در`) are left alone, and Latin/number runs are protected
from the affix logic by sentinels.

This is a curated table, not a full morphological analyser. It covers the
high-frequency cases; if a term needs to be in it, add it to
`_SUFFIX_PRONOUNS` in `postprocess/persian.py` with a test.

## Hallucination filtering

Whisper-family models produce junk on silence and low-energy noise:

```
[Music]  (موسیقی)  ...  !!!
```

`PersianNormalizer.should_drop()` removes segments matching
`postprocess.hallucination_patterns`, `postprocess.music_tag_patterns`, and any
segment with no letters at all. This matters a lot on noisy lecture audio, where
the model can hallucinate a paragraph of plausible Persian fiction during a
20-second pause.

## Language routing

`postprocess/persian.py::is_persian` does a cheap script check that decides which
post-process path (and which LLM prompt language) to use. `persian_ratio` returns
the Arabic-script fraction, which `PostProcessor` records in `final.json` as
`meta.postprocess.persian_ratio` — a fast sanity signal after a run: a Persian
lecture that comes out at `0.31` means something upstream is wrong.

## Model choice for Persian

| Model | Persian | Notes |
| --- | --- | --- |
| `nezamisafa-whisper-fa-v4` | native | Persian-only finetune; expected to win on Persian lectures |
| `whisper-large-v3(-turbo)` | strong | good baseline; benefits most from normalization |
| `parakeet-ultra` | unknown | confirm; Parakeet lineage is English-centric |
| `qwen3-asr-1.7b` | unknown | confirm against the model card |
| `audio8-infinite` | unknown | confirm |
| `llm-corrector` | strong | prompt-driven; see the glossary support |

`backends/nezamisafa.py` pins `language="fa"`, locks `task="transcribe"` and sends
a Persian academic-lecture prompt as `initial_prompt` — a cheap, strong steer for
small models.

## The LLM correction pass

Text-only and multimodal correction both go through
`postprocess/llm.py`. Design points that matter for Persian:

- **Persian prompt by default** (`GLOSSARY_PROMPT`) when the draft contains
  Arabic-script characters, English prompt otherwise.
- **Glossary support**: `--config llm.glossary_path=terms.txt`, one term per line,
  `#` for comments. University jargon (course codes, professor names, local
  terms) is where a general model errs most.
- **Timing preservation**: corrected text is re-aligned to the original word
  timings. Below 55 % alignment the correction is discarded.
- **Chunked with sentence overlap** so cross-sentence context survives the
  context window.

Run it against any OpenAI-compatible endpoint:

```bash
lecturetron config set llm.enabled true
lecturetron config set llm.role corrector
lecturetron config set llm.base_url http://127.0.0.1:8080/v1
lecturetron config set llm.model qwen2.5-7b-instruct
lecturetron run my-lecture
```

## Terminal encoding on Windows

Persian output on a default Windows console (cp1252) raises `UnicodeEncodeError`.
`cli/common.py::ensure_utf8_console` reconfigures `sys.stdout` / `sys.stderr` to
UTF-8 at CLI start, which is sufficient for rich, exporters and tracebacks.

## What is deliberately not done

- **Persian digit-to-word conversion.** The models already emit spoken numbers as
  words (`سیصد`) because that is what was said; converting digits to words would
  be wrong. If a domain needs it, add a toggle.
- **Full morphological analysis.** `hazm`/`spacy` style segmenters are a
  large dependency for a project that must also install a GPU stack. The curated
  affix table covers the cases that actually appear.
- **Diacritisation.** Rarely correct in ASR output; stripping is safer than
  inventing.