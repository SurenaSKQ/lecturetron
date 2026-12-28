from __future__ import annotations

import runpy
from pathlib import Path

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10
    import tomli as tomllib


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/prepare_fleurs_smoke.py"
PREP = runpy.run_path(str(SCRIPT))


def test_fleurs_urls_are_built_for_the_requested_locale() -> None:
    url = PREP["dataset_url"]("en_us", "audio/test.tar.gz")
    assert url.endswith("/data/en_us/audio/test.tar.gz")


@pytest.mark.parametrize("locale", ["../test", "fa-ir", "../../x", "fa_ir?x=y"])
def test_fleurs_locale_cannot_escape_dataset_path(locale: str) -> None:
    with pytest.raises(ValueError, match="invalid FLEURS locale"):
        PREP["dataset_url"](locale, "test.tsv")


def test_manifest_writer_keeps_clean_and_noise_items_in_sync(tmp_path: Path) -> None:
    items = [("123", "123.wav", 4.25)]
    PREP["write_manifests"](tmp_path, items, "en_us", "en")

    clean_text = (tmp_path / "manifest.toml").read_text(encoding="utf-8")
    noisy_text = (tmp_path / "manifest-noisy-10db.toml").read_text(encoding="utf-8")
    clean = tomllib.loads(clean_text)
    noisy = tomllib.loads(noisy_text)
    assert clean["name"] == "fleurs-r-en_us-test-smoke"
    assert noisy["name"] == "fleurs-r-en_us-test-synthetic-noise-10db"
    assert clean["item"] == [
        {
            "id": "123",
            "reference": "references/123.txt",
            "language": "en",
            "seconds": 4.25,
            "audio": "audio/123.wav",
            "notes": "FLEURS-R test split; clean read speech; smoke subset.",
        }
    ]
    assert noisy["item"][0]["audio"] == "audio-noisy-10db/123.wav"
