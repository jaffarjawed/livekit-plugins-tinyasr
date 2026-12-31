"""How many live streams fit on this machine: plays a WAV into N streams at real-time speed.

    python benchmarks/concurrency.py speech.wav --streams 1 2 4 8

CPU is given in cores: 0.10 per stream means about ten streams keep one core busy. `late` is
how long after the last word of a sentence its final text arrived, which includes the 0.48 s
pause TinyASR waits for. When it grows with the number of streams, the machine is full.
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import time
import wave

from livekit import rtc
from livekit.agents import stt
from livekit.plugins import tinyasr

FRAME_SECONDS = 0.02


def read_frames(path: str) -> list[rtc.AudioFrame]:
    with wave.open(path) as wav:
        if wav.getsampwidth() != 2 or wav.getnchannels() != 1:
            raise SystemExit("the WAV must be 16-bit mono")
        rate = wav.getframerate()
        audio = wav.readframes(wav.getnframes()) + bytes(2 * rate)  # and 1 s of silence
    samples = int(rate * FRAME_SECONDS)
    size = samples * 2
    return [
        rtc.AudioFrame(audio[i : i + size], rate, 1, samples)
        for i in range(0, len(audio) - size + 1, size)
    ]


async def run_stream(
    recognizer: tinyasr.STT, frames: list[rtc.AudioFrame], seconds: float, delay: float
) -> list[float]:
    await asyncio.sleep(delay)
    stream = recognizer.stream()
    started = time.time()

    async def feed() -> None:
        for n in range(int(seconds / FRAME_SECONDS)):
            stream.push_frame(frames[n % len(frames)])
            await asyncio.sleep(max(0.0, started + (n + 1) * FRAME_SECONDS - time.time()))
        stream.end_input()

    feeding = asyncio.create_task(feed())
    late = []
    async for event in stream:
        if event.type is stt.SpeechEventType.FINAL_TRANSCRIPT:
            late.append(time.time() - started - event.alternatives[0].end_time)
    await feeding
    return late


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("wav")
    parser.add_argument("--language", default="en")
    parser.add_argument("--streams", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--low-cpu", action="store_true")
    args = parser.parse_args()

    frames = read_frames(args.wav)
    started = time.time()
    tinyasr.load(args.language)
    print(f"model ready in {time.time() - started:.2f} s")
    recognizer = tinyasr.STT(language=args.language, low_cpu=args.low_cpu)
    for count in args.streams:
        cpu, wall = time.process_time(), time.time()
        results = await asyncio.gather(
            *(run_stream(recognizer, frames, args.seconds, i / count) for i in range(count))
        )
        cpu, wall = time.process_time() - cpu, time.time() - wall
        late = sorted(delay for result in results for delay in result)
        print(
            f"{count:3} streams: {cpu / wall:5.2f} cores, {cpu / wall / count:.3f} per stream, "
            f"late {statistics.median(late):.2f} s median, {late[-1]:.2f} s worst"
        )


if __name__ == "__main__":
    asyncio.run(main())
