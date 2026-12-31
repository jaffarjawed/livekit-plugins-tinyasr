"""How TinyASR's output becomes LiveKit events. No model is needed: the native side is faked."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from huggingface_hub.errors import LocalEntryNotFoundError

from livekit import rtc
from livekit.agents import APIConnectionError, APIConnectOptions, stt
from livekit.plugins import tinyasr
from livekit.plugins.tinyasr import _native, models
from livekit.plugins.tinyasr.stt import _join, _to_pcm

EventType = stt.SpeechEventType


def word(text: str, start: float, end: float) -> dict[str, Any]:
    return {"text": text, "start": start, "end": end}


def partial(*words: dict[str, Any]) -> dict[str, Any]:
    return {"type": "partial", "open": list(words), "tail": []}


def commit(*words: dict[str, Any]) -> dict[str, Any]:
    return {"type": "commit", "words": list(words)}


def frame(milliseconds: int = 100, rate: int = 16_000) -> rtc.AudioFrame:
    samples = rate * milliseconds // 1000
    return rtc.AudioFrame(bytes(2 * samples), rate, 1, samples)


class FakeModel:
    languages = ["en"]


@pytest.fixture
def sessions(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Sessions that answer the n-th push of the test with the n-th entry of `script`."""
    created: list[Any] = []

    class FakeSession:
        script: list[list[dict[str, Any]]] = []
        at_finish: list[dict[str, Any]] = []

        def __init__(self, model: Any, **options: Any) -> None:
            self.options = options
            self.keyterms: list[str] = []
            self.samples = 0
            created.append(self)

        def set_keyterms(self, keyterms: list[str]) -> None:
            self.keyterms = keyterms

        def push(self, pcm: np.ndarray) -> list[dict[str, Any]]:
            self.samples += len(pcm)
            return self.script.pop(0) if self.script else []

        def finish(self) -> list[dict[str, Any]]:
            return self.at_finish

    monkeypatch.setattr(_native, "Session", FakeSession)
    monkeypatch.setattr(models, "load", lambda language: FakeModel())
    return created


async def collect(
    stream: tinyasr.SpeechStream, *steps: rtc.AudioFrame | Callable[[], None]
) -> list[stt.SpeechEvent]:
    for step in steps:
        if isinstance(step, rtc.AudioFrame):
            stream.push_frame(step)
        else:
            step()
        await asyncio.sleep(0.02)
    stream.end_input()
    return [event async for event in stream if event.type is not EventType.RECOGNITION_USAGE]


async def test_one_turn(sessions: list[Any]) -> None:
    hello, there = word("Hello", 0.1, 0.4), word("there.", 0.5, 0.9)
    _native.Session.script = [
        [partial()],
        [partial(hello)],
        [{"type": "eou", "at": 1.0, "p": 0.9}, commit(hello, there), partial()],
    ]
    events = await collect(tinyasr.STT().stream(), frame(), frame(), frame(1000))
    assert [event.type for event in events] == [
        EventType.START_OF_SPEECH,
        EventType.INTERIM_TRANSCRIPT,
        EventType.FINAL_TRANSCRIPT,
        EventType.END_OF_SPEECH,
    ]
    final = events[2].alternatives[0]
    assert (final.text, final.start_time, final.end_time) == (
        "Hello there.",
        pytest.approx(0.1, abs=0.01),
        pytest.approx(0.9, abs=0.01),
    )
    assert [str(w) for w in final.words or []] == ["Hello", "there."]
    assert len({event.request_id for event in events}) == 1


async def test_speech_end_time_counts_the_pause_already_heard(sessions: list[Any]) -> None:
    # 1.5 s of audio, and the last word ended at 1.0 s.
    _native.Session.script = [[commit(word("Yes.", 0.6, 1.0)), partial()]]
    events = await collect(tinyasr.STT().stream(), frame(1500))
    assert events[-1].type is EventType.END_OF_SPEECH
    assert events[-1].speech_end_time == pytest.approx(events[-1].created_at - 0.5, abs=0.05)
    assert events[-1].speech_end_time < time.time()


async def test_sentence_finished_mid_speech_does_not_end_the_turn(sessions: list[Any]) -> None:
    following = word("Second", 2.0, 2.4)
    _native.Session.script = [
        [partial(word("First.", 0.1, 0.5), following)],
        [commit(word("First.", 0.1, 0.5)), partial(following)],
        [commit(following), partial()],
    ]
    events = await collect(tinyasr.STT().stream(), frame(), frame(), frame())
    assert [event.type for event in events] == [
        EventType.START_OF_SPEECH,
        EventType.INTERIM_TRANSCRIPT,
        EventType.FINAL_TRANSCRIPT,
        EventType.INTERIM_TRANSCRIPT,
        EventType.FINAL_TRANSCRIPT,
        EventType.END_OF_SPEECH,
    ]


async def test_flush_gives_the_open_words_and_times_stay_on_the_stream(
    sessions: list[Any],
) -> None:
    _native.Session.script = [[partial(word("Stop", 0.1, 0.3))], []]
    _native.Session.at_finish = [commit(word("Stop.", 0.1, 0.3)), partial()]
    stream = tinyasr.STT().stream()
    events = await collect(stream, frame(1000), stream.flush, frame(1000))
    finals = [e.alternatives[0] for e in events if e.type is EventType.FINAL_TRANSCRIPT]
    assert len(sessions) == 2
    assert [round(final.start_time, 1) for final in finals] == [0.1, 1.1]


async def test_flush_without_audio_does_nothing(sessions: list[Any]) -> None:
    stream = tinyasr.STT().stream()
    assert await collect(stream, stream.flush) == []
    assert sessions == []


async def test_keyterms_reach_a_running_stream(sessions: list[Any]) -> None:
    recognizer = tinyasr.STT(keyterms=["Botcadence"])
    stream = recognizer.stream()
    await collect(
        stream,
        frame(),
        lambda: recognizer._update_session_keyterms(["Zapformer", "Botcadence"]),
        frame(),
    )
    assert sessions[0].keyterms == ["Botcadence", "Zapformer"]


async def test_phone_audio_is_resampled(sessions: list[Any]) -> None:
    await collect(tinyasr.STT().stream(), frame(1000, rate=8_000))
    assert sessions[0].samples == pytest.approx(16_000, abs=200)


async def test_recording_in_a_script_without_spaces(monkeypatch: pytest.MonkeyPatch) -> None:
    class Recording(FakeModel):
        def transcribe(self, pcm: np.ndarray, **options: Any) -> list[dict[str, Any]]:
            return [word("你", 0.1, 0.2), word("好", 0.2, 0.3) | {"join": True}]

    monkeypatch.setattr(models, "load", lambda language: Recording())
    event = await tinyasr.STT(language="zh").recognize([frame()])
    heard = event.alternatives[0]
    assert (heard.text, heard.start_time, heard.end_time) == ("你好", 0.1, 0.3)


async def test_failed_download_is_a_connection_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def offline(language: str) -> None:
        raise LocalEntryNotFoundError("offline")

    monkeypatch.setattr(models, "load", offline)
    stream = tinyasr.STT().stream(conn_options=APIConnectOptions(max_retry=0))
    with pytest.raises(APIConnectionError, match="download"):
        await anext(stream)


def test_join_respects_scripts_without_spaces() -> None:
    assert _join([word("Hello,", 0, 1), word("world", 1, 2)]) == "Hello, world"
    assert _join([word("你", 0, 1), word("好", 1, 2) | {"join": True}]) == "你好"


def test_stereo_is_mixed_to_mono() -> None:
    samples = np.array([16384, 0, -16384, -16384], dtype=np.int16)
    pcm = _to_pcm([rtc.AudioFrame(samples.tobytes(), 16_000, 2, 2)])
    assert pcm.tolist() == [0.25, -0.5]
