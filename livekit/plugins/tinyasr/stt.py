"""LiveKit speech-to-text backed by TinyASR."""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from typing import Any

import numpy as np
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectionError,
    APIConnectOptions,
    LanguageCode,
    NotGivenOr,
    stt,
    utils,
)
from livekit.agents.types import TimedString
from livekit.agents.utils import AudioBuffer, is_given

from . import _native, models
from .log import logger

SAMPLE_RATE = 16_000
_USAGE_INTERVAL = 5.0


class STT(stt.STT):
    def __init__(
        self,
        *,
        language: str = "en",
        keyterms: list[str] | None = None,
        beam: int = 4,
        low_cpu: bool = False,
    ) -> None:
        """Create a TinyASR speech-to-text.

        Args:
            language: The one language to recognize, such as ``en`` or ``hi``. TinyASR does
                not detect or switch languages within a stream.
            keyterms: Names and uncommon words to favour. TinyASR ignores common words.
            beam: Search width of the accurate pass. 1 is fastest, 4 is TinyASR's default.
            low_cpu: Refresh live text less often and check for the end of a turn once per
                pause, to fit more calls on a core.
        """
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=True,
                interim_results=True,
                aligned_transcript="word",
                keyterms=True,
                manual_flush=True,
            )
        )
        if beam < 1:
            raise ValueError("beam must be at least 1")
        models.model_for(language)
        self._language = language
        self._keyterms = list(keyterms or [])
        self._session_keyterms: list[str] = []
        self._beam = beam
        self._low_cpu = low_cpu

    @property
    def model(self) -> str:
        return models.model_for(self._language)

    @property
    def provider(self) -> str:
        return "TinyASR"

    def update_options(self, *, keyterms: list[str]) -> None:
        """Replace the key terms, also in streams that are already running."""
        self._keyterms = list(keyterms)

    def _update_session_keyterms(self, keyterms: list[str]) -> None:
        self._session_keyterms = list(keyterms)

    def _all_keyterms(self) -> list[str]:
        return list(dict.fromkeys(self._keyterms + self._session_keyterms))

    def prewarm(self) -> None:
        """Start loading the model in the background."""

        def load() -> None:
            try:
                models.load(self._language)
            except Exception:
                # The first stream loads it again and reports the error to the session.
                logger.warning("could not preload the TinyASR model", exc_info=True)

        threading.Thread(target=load, name="tinyasr-load", daemon=True).start()

    async def _load(self, language: str) -> tuple[_native.Model, str]:
        try:
            model = await asyncio.to_thread(models.load, language)
        except (HfHubHTTPError, LocalEntryNotFoundError) as e:
            raise APIConnectionError(f"could not download the TinyASR model: {e}") from e
        return model, models.language_in(model, language)

    async def _recognize_impl(
        self,
        buffer: AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions,
    ) -> stt.SpeechEvent:
        requested = language if is_given(language) else self._language
        model, code = await self._load(requested)
        frame = rtc.combine_audio_frames(buffer)
        if frame.sample_rate != SAMPLE_RATE:
            resampler = rtc.AudioResampler(
                frame.sample_rate, SAMPLE_RATE, num_channels=frame.num_channels
            )
            pcm = _to_pcm([*resampler.push(frame), *resampler.flush()])
        else:
            pcm = _to_pcm([frame])
        pieces = await asyncio.to_thread(
            model.transcribe,
            pcm,
            language=code,
            beam=self._beam,
            keyterms=self._all_keyterms(),
        )
        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            request_id=utils.shortuuid(),
            alternatives=[
                stt.SpeechData(
                    language=LanguageCode(requested),
                    text=" ".join(p["text"].strip() for p in pieces if p["text"].strip()),
                    start_time=pieces[0]["start"] if pieces else 0.0,
                    end_time=pieces[-1]["end"] if pieces else 0.0,
                )
            ],
        )

    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> SpeechStream:
        return SpeechStream(
            stt=self,
            language=language if is_given(language) else self._language,
            conn_options=conn_options,
        )


class SpeechStream(stt.RecognizeStream):
    def __init__(self, *, stt: STT, language: str, conn_options: APIConnectOptions) -> None:
        models.model_for(language)
        super().__init__(stt=stt, conn_options=conn_options, sample_rate=SAMPLE_RATE)
        self._tinyasr = stt
        self._language = language
        self._speaking = False
        self._request_id = ""
        self._session_start = 0.0  # stream time at which the current session began
        self._received = 0.0  # seconds of audio handed to TinyASR
        self._last_word_end = 0.0
        self._unreported = 0.0

    async def _run(self) -> None:
        model, code = await self._tinyasr._load(self._language)
        session: _native.Session | None = None
        keyterms: list[str] = []

        async for first in self._input_ch:
            # Take everything that is waiting, so a slow moment is caught up in one call.
            batch = [first]
            while not self._input_ch.empty():
                batch.append(self._input_ch.recv_nowait())

            frames: list[rtc.AudioFrame] = []
            for item in [*batch, None]:
                if isinstance(item, rtc.AudioFrame):
                    frames.append(item)
                    continue
                if frames:
                    if session is None:
                        session = await asyncio.to_thread(
                            _native.Session,
                            model,
                            language=code,
                            beam=self._tinyasr._beam,
                            low_cpu=self._tinyasr._low_cpu,
                        )
                        keyterms = []
                        self._session_start = self._received
                    if (wanted := self._tinyasr._all_keyterms()) != keyterms:
                        await asyncio.to_thread(session.set_keyterms, wanted)
                        keyterms = wanted
                    pcm = _to_pcm(frames)
                    frames = []
                    events = await asyncio.to_thread(session.push, pcm)
                    self._received += len(pcm) / SAMPLE_RATE
                    self._unreported += len(pcm) / SAMPLE_RATE
                    self._emit(events)
                    if self._unreported >= _USAGE_INTERVAL:
                        self._report_usage()
                if item is not None and session is not None:
                    # Flushed: finish gives the words still open. A finished session takes
                    # no more audio, so the next frame starts another.
                    self._emit(await asyncio.to_thread(session.finish))
                    session = None

        self._report_usage()

    def _emit(self, events: list[dict[str, Any]]) -> None:
        for event in events:
            if event["type"] == "commit":
                self._send(stt.SpeechEventType.FINAL_TRANSCRIPT, event["words"])
            elif event["type"] == "partial":
                if words := event["open"] + event["tail"]:
                    self._send(stt.SpeechEventType.INTERIM_TRANSCRIPT, words)
                elif self._speaking:
                    # Nothing is open any more. A sentence that becomes final while the
                    # speaker goes on always leaves the next one open.
                    self._end_speech()

    def _send(self, type: stt.SpeechEventType, words: list[dict[str, Any]]) -> None:
        offset = self._session_start + self.start_time_offset
        if not self._speaking:
            self._speaking = True
            self._request_id = str(uuid.uuid4())
            self._event_ch.send_nowait(
                stt.SpeechEvent(
                    type=stt.SpeechEventType.START_OF_SPEECH, request_id=self._request_id
                )
            )
        self._last_word_end = self._session_start + words[-1]["end"]
        self._event_ch.send_nowait(
            stt.SpeechEvent(
                type=type,
                request_id=self._request_id,
                alternatives=[
                    stt.SpeechData(
                        language=LanguageCode(self._language),
                        text=_join(words),
                        start_time=words[0]["start"] + offset,
                        end_time=words[-1]["end"] + offset,
                        words=[
                            TimedString(
                                text=word["text"],
                                start_time=word["start"] + offset,
                                end_time=word["end"] + offset,
                            )
                            for word in words
                        ],
                    )
                ],
            )
        )

    def _end_speech(self) -> None:
        self._speaking = False
        self._event_ch.send_nowait(
            stt.SpeechEvent(
                type=stt.SpeechEventType.END_OF_SPEECH,
                request_id=self._request_id,
                # The pause was heard before it was acted on. Without this, LiveKit would
                # start its own endpointing delay only now.
                speech_end_time=time.time() - max(self._received - self._last_word_end, 0.0),
            )
        )

    def _report_usage(self) -> None:
        if self._unreported:
            self._event_ch.send_nowait(
                stt.SpeechEvent(
                    type=stt.SpeechEventType.RECOGNITION_USAGE,
                    recognition_usage=stt.RecognitionUsage(audio_duration=self._unreported),
                )
            )
            self._unreported = 0.0


def _to_pcm(frames: list[rtc.AudioFrame]) -> np.ndarray:
    """16-bit frames as one mono float32 array in [-1, 1]."""
    parts = [
        np.frombuffer(frame.data, dtype=np.int16)
        .reshape(-1, frame.num_channels)
        .mean(axis=1, dtype=np.float32)
        for frame in frames
    ]
    return np.concatenate(parts) / 32768.0 if parts else np.zeros(0, dtype=np.float32)


def _join(words: list[dict[str, Any]]) -> str:
    """Words as text. ``join`` marks one written without a space before it, as in Chinese."""
    return "".join(
        word["text"] if i == 0 or word.get("join") else f" {word['text']}"
        for i, word in enumerate(words)
    )
