#!/usr/bin/env python3
"""Fetch a small, pinned Persian FLEURS-R evaluation subset.

Audio is streamed from the pinned archive and stops after the requested number
of utterances. The archive itself is not retained in the workspace.
"""

from __future__ import annotations

import argparse
import csv
import io
import tarfile
import urllib.request
import wave
from pathlib import Path


REVISION = "c621c0b7b569dcebcd50273a187a35d1a1fc895f"
BASE_URL = f"https://huggingface.co/datasets/google/fleurs-r/resolve/{REVISION}"
TSV_URL = f"{BASE_URL}/data/fa_ir/test.tsv"
AUDIO_URL = f"{BASE_URL}/data/fa_ir/audio/test.tar.gz"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "eval/corpora/fleurs-fa-smoke"


def fetch_metadata() -> dict[str, str]:
    with urllib.request.urlopen(TSV_URL, timeout=60) as response:
        text = io.TextIOWrapper(response, encoding="utf-8")
        rows = csv.reader(text, delimiter="\t")
        return {row[1]: row[2] for row in rows if len(row) >= 3}


def prepare(output: Path, limit: int) -> int:
    metadata = fetch_metadata()
    audio_dir = output / "audio"
    references_dir = output / "references"
    audio_dir.mkdir(parents=True, exist_ok=True)
    references_dir.mkdir(parents=True, exist_ok=True)

    items: list[tuple[str, str, float]] = []
    with urllib.request.urlopen(AUDIO_URL, timeout=60) as response:
        with tarfile.open(fileobj=response, mode="r|gz") as archive:
            for member in archive:
                if not member.isfile() or not member.name.lower().endswith(".wav"):
                    continue
                name = Path(member.name).name
                reference = metadata.get(name)
                source = archive.extractfile(member)
                if reference is None or source is None:
                    continue

                audio_path = audio_dir / name
                with audio_path.open("wb") as target:
                    target.write(source.read())
                with wave.open(str(audio_path), "rb") as audio:
                    seconds = audio.getnframes() / audio.getframerate()

                (references_dir / f"{Path(name).stem}.txt").write_text(
                    f"{reference}\n", encoding="utf-8"
                )
                items.append((Path(name).stem, name, seconds))
                if len(items) == limit:
                    break

    if len(items) != limit:
        raise RuntimeError(f"expected {limit} matched WAV entries, found {len(items)}")

    manifest = [
        'name = "fleurs-r-fa-ir-test-smoke"',
        "",
        "# Clean read Persian speech, extracted from the pinned FLEURS-R test split.",
    ]
    for item_id, name, seconds in items:
        manifest.extend(
            [
                "",
                "[[item]]",
                f'id = "{item_id}"',
                f'audio = "audio/{name}"',
                f'reference = "references/{item_id}.txt"',
                'language = "fa"',
                f"seconds = {seconds:.6f}",
                'notes = "FLEURS-R test split; clean read speech; smoke subset."',
            ]
        )
    (output / "manifest.toml").write_text("\n".join(manifest) + "\n", encoding="utf-8")
    return len(items)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int, default=8)
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("--limit must be greater than zero")
    count = prepare(args.output_dir, args.limit)
    print(f"Prepared {count} Persian FLEURS-R items in {args.output_dir}")


if __name__ == "__main__":
    main()
