from __future__ import annotations

import pytest

from livekit.plugins import tinyasr
from livekit.plugins.tinyasr import models


class Loaded:
    languages = ["zh-Hans", "zh-Hant", "sr", "sr_latn", "no-Bokmål", "no-Nynorsk"]


@pytest.mark.parametrize(
    ("language", "model"),
    [
        ("en", "en-ru-uk"),
        ("en-US", "en-ru-uk"),
        ("hi", "hi-mr-ur"),
        ("bn", "bn"),
        ("nb", "nl-sv-no-da-is-af"),
        ("sr_latn", "bg-sr-hr-bs-sl-mk"),
        ("zh-TW", "zh"),
        ("nb-NO", "nl-sv-no-da-is-af"),
        ("ckb-IQ", "ku"),
    ],
)
def test_language_picks_its_model(language: str, model: str) -> None:
    assert tinyasr.STT(language=language).model == model


@pytest.mark.parametrize("language", ["multi", "en,hi", "xx", ""])
def test_unsupported_language_is_rejected_at_once(language: str) -> None:
    with pytest.raises(ValueError, match="one language"):
        tinyasr.STT(language=language)


@pytest.mark.parametrize(
    ("language", "code"),
    [
        ("zh-hant", "zh-Hant"),
        ("zh-TW", "zh-Hant"),
        ("zh_TW", "zh-Hant"),
        ("zh-Hant-TW", "zh-Hant"),
        ("zh-CN", "zh"),
        ("sr-Latn-RS", "sr_latn"),
        ("sr-RS", "sr"),
        ("nb-NO", "no-Bokmål"),
        ("no", "no"),
    ],
)
def test_variant_is_kept_only_if_the_model_has_it(language: str, code: str) -> None:
    assert models.language_in(Loaded(), language) == code  # type: ignore[arg-type]


def test_beam_is_checked() -> None:
    with pytest.raises(ValueError, match="beam"):
        tinyasr.STT(beam=0)
