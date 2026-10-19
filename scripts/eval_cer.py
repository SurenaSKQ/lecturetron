#!/usr/bin/env python
"""Score a transcript against a hand-corrected reference.

The metric is the character error rate, which suits Persian because the word
boundaries in a transcription are noisy. The score names the substitutions,
the deletions and the insertions, so a report can say which one grew.

    python scripts/eval_cer.py --reference ref.txt --hypothesis hyp.txt
    python scripts/eval_cer.py --manifest eval/manifest.toml --hypothesis-dir out/
    python scripts/eval_cer.py --reference ref.txt --hypothesis hyp.txt --json

The manifest form scores every item of a corpus and reports the mean, which
is the number to compare two engines on.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lecturetron.eval import character_error_rate, load_eval_set, read_reference


@dataclass
class ItemScore:
    """The score of one item."""

    item: str
    cer: float
    substitutions: int
    deletions: int
    insertions: int
    reference_chars: int
    hypothesis_chars: int


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Score a transcript against a hand-corrected reference.",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=None,
        help="The hand-corrected reference transcript.",
    )
    parser.add_argument(
        "--hypothesis",
        type=Path,
        default=None,
        help="The transcript to score.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="An evaluation manifest, to score a whole corpus.",
    )
    parser.add_argument(
        "--hypothesis-dir",
        type=Path,
        default=None,
        help="A directory holding one transcript per item, named <id>.txt.",
    )
    parser.add_argument(
        "--item",
        default=None,
        help="Score one item of the manifest, by id.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Write the scores as JSON.",
    )
    return parser


def score_pair(item: str, reference: str, hypothesis: str) -> ItemScore:
    """Score one hypothesis against one reference."""
    result = character_error_rate(reference, hypothesis)
    return ItemScore(
        item=item,
        cer=result.cer,
        substitutions=result.substitutions,
        deletions=result.deletions,
        insertions=result.insertions,
        reference_chars=result.reference_chars,
        hypothesis_chars=result.hypothesis_chars,
    )


def score_single(args: argparse.Namespace) -> list[ItemScore]:
    """Score one reference against one hypothesis."""
    if args.reference is None or args.hypothesis is None:
        msg = "a single score needs both --reference and --hypothesis"
        raise SystemExit(msg)
    reference = read_reference(args.reference)
    hypothesis = args.hypothesis.read_text(encoding="utf-8")
    return [score_pair(args.reference.name, reference, hypothesis)]


def score_corpus(args: argparse.Namespace) -> list[ItemScore]:
    """Score every item of a manifest."""
    if args.manifest is None:
        msg = "a corpus score needs --manifest"
        raise SystemExit(msg)
    corpus = load_eval_set(args.manifest)
    scores: list[ItemScore] = []
    for entry in corpus.items:
        if args.item is not None and entry.id != args.item:
            continue
        hypothesis_path = _hypothesis_path(args, entry.id)
        if hypothesis_path is None or not hypothesis_path.is_file():
            print(f"skipping {entry.id}: no transcript at {hypothesis_path}")
            continue
        reference = read_reference(entry.reference)
        hypothesis = hypothesis_path.read_text(encoding="utf-8")
        scores.append(score_pair(entry.id, reference, hypothesis))
    if not scores:
        msg = "no item of the manifest was scored"
        raise SystemExit(msg)
    return scores


def _hypothesis_path(args: argparse.Namespace, item_id: str) -> Path | None:
    """Where the transcript of an item lives."""
    if args.hypothesis is not None:
        return args.hypothesis
    if args.hypothesis_dir is not None:
        return args.hypothesis_dir / f"{item_id}.txt"
    return None


def report(scores: list[ItemScore], as_json: bool) -> None:
    """Print the scores, and the mean over the corpus."""
    if as_json:
        payload = {
            "items": [
                {
                    "item": score.item,
                    "cer": score.cer,
                    "substitutions": score.substitutions,
                    "deletions": score.deletions,
                    "insertions": score.insertions,
                    "reference_chars": score.reference_chars,
                    "hypothesis_chars": score.hypothesis_chars,
                }
                for score in scores
            ],
            "mean_cer": mean_cer(scores),
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    for score in scores:
        print(
            f"{score.item}: CER {score.cer * 100:.2f}%  "
            f"S {score.substitutions}  D {score.deletions}  I {score.insertions}  "
            f"ref {score.reference_chars}  hyp {score.hypothesis_chars}"
        )
    if len(scores) > 1:
        print(f"mean: CER {mean_cer(scores) * 100:.2f}%  over {len(scores)} item(s)")


def mean_cer(scores: list[ItemScore]) -> float:
    """The mean error rate, weighted by the length of the references.

    The plain mean would let a two minute item count as much as a thirty
    minute one, so the references decide the weight.
    """
    total = sum(score.reference_chars for score in scores)
    if total == 0:
        return 0.0
    return sum(score.cer * score.reference_chars for score in scores) / total


def main() -> int:
    args = build_parser().parse_args()
    if args.manifest is not None:
        scores = score_corpus(args)
    else:
        scores = score_single(args)
    report(scores, args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
