"""The real library and the real English model (about 33 MB, downloaded once) on phone audio."""

from __future__ import annotations

import asyncio
import wave
from pathlib import Path

import pytest

from livekit import rtc
from livekit.agents import stt
from livekit.plugins import tinyasr

SPOKEN = "this is an important way to distinguish between some verbs and objects"


def frames(seconds_of_silence: float) -> list[rtc.AudioFrame]:
    with wave.open(str(Path(__file__).parent / "verbs_8khz.wav")) as wav:
        rate = wav.getframerate()
        audio = wav.readframes(wav.getnframes()) + bytes(2 * int(rate * seconds_of_silence))
    size = rate // 50 * 2
    return [
        rtc.AudioFrame(audio[i : i + size], rate, 1, size // 2)
        for i in range(0, len(audio) - size + 1, size)
    ]


def plain(text: str) -> str:
    return "".join(c for c in text.lower() if c.isalpha() or c == " ").strip()


@pytest.fixture(scope="module", autouse=True)
def loaded() -> None:
    tinyasr.load("en")


async def test_stream_hears_the_sentence_and_the_end_of_the_turn() -> None:
    stream = tinyasr.STT(language="en").stream()
    for frame in frames(seconds_of_silence=1.0):
        stream.push_frame(frame)
        await asyncio.sleep(0.002)
    stream.end_input()
    events = [event async for event in stream]
    types = [event.type for event in events]
    text = " ".join(
        event.alternatives[0].text
        for event in events
        if event.type is stt.SpeechEventType.FINAL_TRANSCRIPT
    )
    assert plain(text) == SPOKEN
    assert types[0] is stt.SpeechEventType.START_OF_SPEECH
    assert stt.SpeechEventType.INTERIM_TRANSCRIPT in types
    assert types.count(stt.SpeechEventType.END_OF_SPEECH) == 1
    assert sum(
        event.recognition_usage.audio_duration for event in events if event.recognition_usage
    ) == pytest.approx(7.0, abs=0.1)


async def test_closing_mid_speech_is_safe() -> None:
    recognizer = tinyasr.STT(language="en")
    streams = [recognizer.stream() for _ in range(4)]
    for frame in frames(seconds_of_silence=0.0)[:150]:
        for stream in streams:
            stream.push_frame(frame)
    await asyncio.sleep(0.05)
    await asyncio.gather(*(stream.aclose() for stream in streams))


async def test_recognize_a_recording() -> None:
    event = await tinyasr.STT(language="en").recognize(frames(seconds_of_silence=0.0))
    assert plain(event.alternatives[0].text) == SPOKEN


def test_corrupt_model_gives_a_reason() -> None:
    with pytest.raises(ValueError, match="could not load"):
        tinyasr.models._native.Model(b"nonsense", b"nonsense")
