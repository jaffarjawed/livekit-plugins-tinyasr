"""Which model file serves which language, and how it is downloaded and loaded."""

from __future__ import annotations

import gzip
import threading
from pathlib import Path

from huggingface_hub import hf_hub_download

from . import _native
from .log import logger

REPO_ID = "TelegramMessenger/TinyASR"
# Pinned so a new upload cannot change results, or the file format, under a release.
REVISION = "0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239"

_VAD_FILE = "models/silero_vad.onnx.gz"

# Where two files know a language, the one TinyASR's benchmark reports for it is used.
_MODEL_FILES = (
    "am",
    "ar",
    "be",
    "bg-sr-hr-bs-sl-mk",
    "bn",
    "el",
    "en-es-it-pt",
    "en-km",
    "en-ru-uk",
    "fa",
    "fr-de",
    "gu-bn-pa-si-or-as",
    "he",
    "hi-mr-ur",
    "hu-fi-et",
    "id-ms",
    "ja",
    "ka-hy",
    "kk-ky",
    "ko",
    "ku",
    "lt-lv",
    "mn",
    "my",
    "nl-sv-no-da-is-af",
    "pl-cs-sk",
    "ro-sq",
    "ta-te-kn-ml",
    "tg",
    "th-lo",
    "tk",
    "tr-az",
    "tt-ba",
    "uz",
    "vi",
    "yue",
    "zh",
)
_PREFERRED = {"en": "en-ru-uk", "bn": "bn"}

LANGUAGE_MODELS: dict[str, str] = {
    code: _PREFERRED.get(code, model) for model in _MODEL_FILES for code in model.split("-")
}
"""Language code to the name of the model file that serves it."""

# Common codes for what the model files name differently.
_ALIASES = {
    "nb": "no-Bokmål",
    "nn": "no-Nynorsk",
    "sr-latn": "sr_latn",
    "zh-tw": "zh-Hant",
    "zh-hk": "zh-Hant",
    "ckb": "ku-Sorani",
    "kmr": "ku-Kurmanji",
}

_loaded: dict[str, _native.Model] = {}
_load_lock = threading.Lock()


def _prefixes(language: str) -> list[str]:
    """``zh_Hant_TW`` as ``zh-hant-tw``, ``zh-hant`` and ``zh``: the most exact first."""
    parts = language.lower().replace("_", "-").split("-")
    return ["-".join(parts[:n]) for n in range(len(parts), 0, -1)]


def _own_name(language: str) -> str:
    return next((_ALIASES[p] for p in _prefixes(language) if p in _ALIASES), language)


def model_for(language: str) -> str:
    """Name of the model file for a language code such as ``en``, ``en-US`` or ``zh-Hant``."""
    base = _prefixes(_own_name(language))[-1]
    if base not in LANGUAGE_MODELS:
        raise ValueError(
            f"TinyASR has no model for language {language!r}. It takes one language per "
            f"stream: {', '.join(sorted(LANGUAGE_MODELS))}"
        )
    return LANGUAGE_MODELS[base]


def language_in(model: _native.Model, language: str) -> str:
    """The model's own code for a language: its exact variant if it has one, else the base."""
    known = {_prefixes(code)[0]: code for code in model.languages}
    prefixes = _prefixes(_own_name(language))
    return next((known[p] for p in prefixes if p in known), prefixes[-1])


def _fetch(filename: str) -> Path:
    return Path(hf_hub_download(REPO_ID, filename, revision=REVISION))


def download(*languages: str) -> None:
    """Download the model files for these languages, for example while building an image."""
    for model in sorted({model_for(language) for language in languages}):
        logger.info("downloading TinyASR model %s", model)
        _fetch(f"models/{model}.tzf.gz")
    _fetch(_VAD_FILE)


def load(language: str) -> _native.Model:
    """Load the model for a language, downloading it if needed. Loaded once per process."""
    name = model_for(language)
    with _load_lock:
        if name not in _loaded:
            _loaded[name] = _native.Model(
                gzip.decompress(_fetch(f"models/{name}.tzf.gz").read_bytes()),
                gzip.decompress(_fetch(_VAD_FILE).read_bytes()),
            )
        return _loaded[name]
