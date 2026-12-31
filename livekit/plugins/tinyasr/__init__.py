"""TinyASR speech-to-text for LiveKit Agents, running inside the agent process."""

import os

from livekit.agents import Plugin

from .log import logger
from .models import LANGUAGE_MODELS, download, load
from .stt import STT, SpeechStream
from .version import __version__

__all__ = [
    "LANGUAGE_MODELS",
    "STT",
    "SpeechStream",
    "__version__",
    "download",
    "load",
]


class TinyASRPlugin(Plugin):
    def __init__(self) -> None:
        super().__init__(__name__, __version__, __package__, logger)

    def download_files(self) -> None:
        # `download-files` takes no arguments, and all languages together are over 1 GB.
        download(*os.environ.get("TINYASR_LANGUAGES", "en").replace(",", " ").split())


Plugin.register_plugin(TinyASRPlugin())
