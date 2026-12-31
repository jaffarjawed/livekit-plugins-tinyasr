"""ctypes binding for the bundled tinyasr library (native/tinyasr/include/tinyasr.h)."""

from __future__ import annotations

import ctypes
import json
import sys
from ctypes import POINTER, c_char_p, c_float, c_int, c_size_t, c_uint32, c_void_p
from pathlib import Path
from typing import Any

import numpy as np

_LIBRARY = {"darwin": "libtinyasr_c.dylib", "win32": "tinyasr_c.dll"}.get(
    sys.platform, "libtinyasr_c.so"
)
_ERROR_SIZE = 512


def _open_library() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(Path(__file__).parent / _LIBRARY))
    signatures: dict[str, tuple[Any, list[Any]]] = {
        "tinyasr_load": (
            c_void_p,
            [c_char_p, c_size_t, c_char_p, c_size_t, c_char_p, c_size_t],
        ),
        "tinyasr_free": (None, [c_void_p]),
        "tinyasr_lang_count": (c_uint32, [c_void_p]),
        "tinyasr_lang": (c_char_p, [c_void_p, c_uint32]),
        "tinyasr_session_new": (
            c_void_p,
            [c_void_p, c_char_p, c_void_p, c_uint32, c_int, c_char_p, c_size_t],
        ),
        "tinyasr_session_push": (c_char_p, [c_void_p, POINTER(c_float), c_size_t]),
        "tinyasr_session_finish": (c_char_p, [c_void_p]),
        "tinyasr_session_set_context": (
            None,
            [c_void_p, c_char_p, c_char_p, c_char_p, c_float],
        ),
        "tinyasr_session_free": (None, [c_void_p]),
        "tinyasr_file_new": (
            c_void_p,
            [c_void_p, c_char_p, c_uint32, c_char_p, c_size_t],
        ),
        "tinyasr_file_set_context": (
            None,
            [c_void_p, c_char_p, c_char_p, c_char_p, c_float],
        ),
        "tinyasr_file_push": (None, [c_void_p, POINTER(c_float), c_size_t]),
        "tinyasr_file_finish": (None, [c_void_p]),
        "tinyasr_file_next": (c_char_p, [c_void_p]),
        "tinyasr_file_free": (None, [c_void_p]),
    }
    for name, (restype, argtypes) in signatures.items():
        function = getattr(lib, name)
        function.restype = restype
        function.argtypes = argtypes
    return lib


_lib = _open_library()


def _samples(pcm: np.ndarray) -> Any:
    return pcm.ctypes.data_as(POINTER(c_float))


def _context(keyterms: list[str]) -> bytes | None:
    return "\n".join(keyterms).encode() or None


class Model:
    """A loaded model file. Read-only once loaded, so sessions on any thread can share it."""

    def __init__(self, asr: bytes, vad: bytes) -> None:
        error = ctypes.create_string_buffer(_ERROR_SIZE)
        self._ptr = _lib.tinyasr_load(asr, len(asr), vad, len(vad), error, _ERROR_SIZE)
        if not self._ptr:
            raise ValueError(f"could not load the TinyASR model: {error.value.decode()}")
        self.languages = [
            _lib.tinyasr_lang(self._ptr, i).decode()
            for i in range(_lib.tinyasr_lang_count(self._ptr))
        ]

    # Sessions keep a reference to their model and running calls keep one to their
    # session, so memory is never freed while a worker thread still uses it.
    def __del__(self, _free: Any = _lib.tinyasr_free) -> None:
        if getattr(self, "_ptr", None):
            _free(self._ptr)

    def transcribe(
        self, pcm: np.ndarray, *, language: str, beam: int, keyterms: list[str]
    ) -> list[dict[str, Any]]:
        """The words of a whole recording (16 kHz mono float32), heard with full context."""
        error = ctypes.create_string_buffer(_ERROR_SIZE)
        file = _lib.tinyasr_file_new(self._ptr, language.encode(), beam, error, _ERROR_SIZE)
        if not file:
            raise ValueError(error.value.decode())
        try:
            _lib.tinyasr_file_set_context(file, _context(keyterms), None, None, 0.0)
            _lib.tinyasr_file_push(file, _samples(pcm), len(pcm))
            _lib.tinyasr_file_finish(file)
            words: list[dict[str, Any]] = []
            while (piece := _lib.tinyasr_file_next(file)) is not None:
                words.extend(json.loads(piece))
            return words
        finally:
            _lib.tinyasr_file_free(file)


class Session:
    """One live recognition. Not thread-safe: make one call at a time."""

    def __init__(self, model: Model, *, language: str, beam: int, low_cpu: bool) -> None:
        error = ctypes.create_string_buffer(_ERROR_SIZE)
        self._model = model
        self._ptr = _lib.tinyasr_session_new(
            model._ptr, language.encode(), None, beam, int(low_cpu), error, _ERROR_SIZE
        )
        if not self._ptr:
            raise ValueError(error.value.decode())

    def __del__(self, _free: Any = _lib.tinyasr_session_free) -> None:
        if getattr(self, "_ptr", None):
            _free(self._ptr)

    def set_keyterms(self, keyterms: list[str]) -> None:
        _lib.tinyasr_session_set_context(self._ptr, _context(keyterms), None, None, 0.0)

    def push(self, pcm: np.ndarray) -> list[dict[str, Any]]:
        """Feed 16 kHz mono float32 audio and return what changed."""
        return json.loads(_lib.tinyasr_session_push(self._ptr, _samples(pcm), len(pcm)))

    def finish(self) -> list[dict[str, Any]]:
        """End the audio: every remaining word becomes final."""
        return json.loads(_lib.tinyasr_session_finish(self._ptr))
