+==================================================================+
| THE EVALUATION CORPUS                                            |
+==================================================================+

The manifest here names the corpus. The recordings and the hand-corrected
transcripts do not live in this repository, and the paths below point at
them.

  items/lecture-01/audio.wav
  items/lecture-01/reference.txt

Nothing here is read until a manifest names it, so the empty state is
safe. To use a corpus, point the manifest at the files and run:

  python scripts/eval_cer.py --manifest eval/manifest.toml \
      --hypothesis-dir out/

For one reference/hypothesis pair with the Rust CLI:

  cargo run -p lecturetron-cli -- eval score \
      --reference eval/items/lecture-01/reference.txt \
      --hypothesis out/lecture-01.txt

To score available outputs for every manifest item:

  cargo run -p lecturetron-cli -- eval corpus \
      --manifest eval/manifest.toml --hypothesis-dir out/

To produce raw outputs with a selected Rust adapter, model, and device, use
`lecturetron eval transcribe`; see docs/evaluation.txt for the full command.

docs/evaluation.txt holds the format, the rules for writing a reference
and the way to score an engine.

The corpus is empty today, and no engine has been scored against a
hand-corrected reference. Every claim about Persian quality in this
repository rests on the readme rather than on a number.
