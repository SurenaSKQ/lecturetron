"""The evaluation corpus: a manifest, the items, and their references.

The manifest is a TOML file that names the recordings and where their
reference transcripts live:

  name = "persian-lectures"

  [[item]]
  id = "lecture-01"
  audio = "items/lecture-01/audio.wav"
  reference = "items/lecture-01/reference.txt"
  language = "fa"
  seconds = 1800.0
  notes = "one speaker, a lecture hall, recorded on a phone"

The paths are relative to the manifest, so a corpus can live on a disk that
the repository does not know about.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

from lecturetron.errors import LectureTronError

__all__ = ["EvalItem", "EvalSet", "load_eval_set", "read_reference"]


@dataclass(slots=True)
class EvalItem:
    """One recording with its hand-corrected reference."""

    id: str
    audio: Path
    reference: Path
    language: str = "fa"
    seconds: float = 0.0
    notes: str = ""


@dataclass(slots=True)
class EvalSet:
    """A named set of evaluation items."""

    name: str
    root: Path
    items: list[EvalItem] = field(default_factory=list)

    def item(self, item_id: str) -> EvalItem:
        """The item with that id, or an error naming the ones that exist."""
        for entry in self.items:
            if entry.id == item_id:
                return entry
        known = ", ".join(entry.id for entry in self.items) or "none"
        msg = f"no evaluation item named {item_id!r}; the set holds: {known}"
        raise LectureTronError(msg)


def load_eval_set(manifest: str | Path) -> EvalSet:
    """Read a manifest and the items it names."""
    path = Path(manifest)
    if not path.is_file():
        msg = f"evaluation manifest not found: {path}"
        raise LectureTronError(msg)

    data = _read_toml(path)
    root = path.parent
    name = str(data.get("name", root.name))
    items: list[EvalItem] = []
    for entry in data.get("item", []):
        if not isinstance(entry, dict):
            msg = f"the manifest {path.name} has an item that is not a table"
            raise LectureTronError(msg)
        item_id = str(entry.get("id", "")).strip()
        if not item_id:
            msg = f"the manifest {path.name} has an item with no id"
            raise LectureTronError(msg)
        audio = str(entry.get("audio", "")).strip()
        reference = str(entry.get("reference", "")).strip()
        if not audio or not reference:
            msg = f"the item {item_id!r} needs both an audio and a reference path"
            raise LectureTronError(msg)
        items.append(
            EvalItem(
                id=item_id,
                audio=root / audio,
                reference=root / reference,
                language=str(entry.get("language", "fa")),
                seconds=float(entry.get("seconds", 0.0)),
                notes=str(entry.get("notes", "")),
            )
        )
    if not items:
        msg = f"the manifest {path.name} names no items"
        raise LectureTronError(msg)
    return EvalSet(name=name, root=root, items=items)


def read_reference(path: str | Path) -> str:
    """Read a reference transcript.

    A reference is plain text. Blank lines and the comment lines that start
    with a hash are dropped, so the file can carry notes about the recording
    beside the text itself.
    """
    file_path = Path(path)
    if not file_path.is_file():
        msg = f"reference transcript not found: {file_path}"
        raise LectureTronError(msg)
    kept: list[str] = []
    for line in file_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        kept.append(stripped)
    return "\n".join(kept)


def _read_toml(path: Path) -> dict:
    if sys.version_info >= (3, 11):
        import tomllib
    else:  # pragma: no cover - python 3.10
        import tomli as tomllib  # type: ignore[no-redef]
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        msg = f"could not parse the evaluation manifest {path.name}: {exc}"
        raise LectureTronError(msg) from exc
