# livekit-plugins-tinyasr

Streaming speech-to-text for [LiveKit Agents](https://github.com/livekit/agents)
with [TinyASR](https://github.com/dkaraush/tinyasr), Telegram's open-source
speech recognizer. It runs inside your agent process, on the CPU.

- **No speech-to-text API**: no key, no per-minute fee, and the plugin sends no
  audio anywhere.
- **Small**: about 35 MB to download per model, about 200 MB of memory, no GPU.
- **70+ languages**, one per stream.
- **Made for live calls**: live text, final text, word times and key terms, with
  end-of-turn detection from the audio in six languages.

This is an independent, community-maintained package. It is not affiliated with
or endorsed by LiveKit, Inc. or Telegram.

## Install

```bash
pip install livekit-plugins-tinyasr
```

Wheels are published for Linux (x86-64 and ARM64), macOS (Apple silicon) and
Windows (x86-64). Elsewhere, pip builds the library from source, which needs
[Rust](https://rustup.rs).

## Use

```python
from livekit.agents import AgentServer, AgentSession, JobProcess
from livekit.plugins import tinyasr


def setup(proc: JobProcess) -> None:
    tinyasr.load("en")  # ready before the first call


server = AgentServer(setup_fnc=setup)

session = AgentSession(
    stt=tinyasr.STT(language="en", keyterms=["Botcadence"]),
    turn_handling={"turn_detection": "stt"},  # not for every language, see below
    # llm=..., tts=...
)
```

[examples/agent.py](https://github.com/jaffarjawed/livekit-plugins-tinyasr/blob/main/examples/agent.py)
is a complete agent.

| Option | Default | Purpose |
| --- | --- | --- |
| `language` | `"en"` | The one language to recognize, such as `en`, `hi`, `es` or `zh-Hant`. |
| `keyterms` | none | Names and uncommon words to favour. |
| `beam` | `4` | Search width. `1` is fastest. |
| `low_cpu` | `False` | Refreshes live text less often to fit more calls on a core. |

`tinyasr.LANGUAGE_MODELS` lists the languages and the model file each one uses.

### Turn detection

Choose the setting by language:

| Language | Setting | How a turn ends |
| --- | --- | --- |
| English, Spanish, Italian, Portuguese, Russian, Ukrainian | `turn_handling={"turn_detection": "stt"}` | TinyASR judges from the audio whether the caller has finished. |
| All others | `turn_handling={"turn_detection": inference.TurnDetector(version="v1-mini")}` | LiveKit's local detector ends the turn, and the plugin finishes its text at once. |

`inference` is imported from `livekit.agents`.

- **English and Spanish with `"stt"`**: final text came about 0.7 s after the last
  word. When TinyASR expects the caller to go on, it waits for 3 s of silence, which
  happened in 1 of 48 recordings.
- **Other languages with `"stt"`**: their models cannot judge the end of a turn and
  always wait for 1.6 s of silence. In Hindi, final text came after about 2 s.
- **LiveKit's local detector**: in Hindi, turns ended 0.4 to 1.1 s after the caller
  stopped, but 2 of 6 long sentences were split at a pause. A higher `min_delay` in
  LiveKit's endpointing options trades speed for fewer splits. LiveKit has
  tuned it for 14 languages, among them Hindi, Arabic, French, German, Japanese and
  Chinese. Test it before you rely on it in another one.
- **Keeping audio on your server**: with `python agent.py dev`, and for agents hosted
  on LiveKit Cloud, LiveKit's own defaults send the caller's audio to LiveKit
  Inference to detect turns and interruptions. The settings above keep turn detection
  local. For interruptions, add `"interruption": {"mode": "vad"}` to `turn_handling`.

### Models in a Docker image

Models are downloaded from Hugging Face on first use. To include them in an
image, name the languages and run LiveKit's `download-files` command:

```dockerfile
ENV TINYASR_LANGUAGES="en hi"
RUN python agent.py download-files
```

## What to expect

**Accuracy.** Words wrong, on 40 recordings per language of people reading
sentences ([FLEURS](https://huggingface.co/datasets/google/fleurs)), converted to
8 kHz telephone quality and streamed through this plugin:

| English | Hindi | Spanish |
| ---: | ---: | ---: |
| 8.5% | 6.9% | 4.1% |

This is a small sample of clear speech, without noise or overlapping voices, and
recordings containing numbers are left out. In the same test the best commercial
streaming services had about 3 to 4% of words wrong in English. If accuracy matters
more to you than cost or privacy, compare before you choose. TinyASR publishes
[a larger benchmark](https://dkaraush.github.io/tinyasr/benchmark.html).

**Capacity.** It depends on the processor. Measured with every stream speaking all
the time, on servers with 4 virtual cores:

| Processor | Cores per stream | Final text after the last word, 4 streams | 12 streams |
| --- | ---: | ---: | ---: |
| AMD EPYC 9V45 | 0.13 | 0.65 s | 0.87 s |
| Arm Neoverse-V3 | 0.20 | 0.71 s | 0.96 s |
| AMD EPYC 7763 (older) | 0.32 | 0.84 s | 2.41 s, overloaded |

Measure your own server with a recording of your own:

```bash
python benchmarks/concurrency.py speech.wav --streams 1 4 8
```

**Limits.**

- One language per stream. It does not detect the language or follow a caller who
  switches.
- No speaker labels and no confidence scores.
- Each LiveKit job runs in its own process, so each call holds its own copy of the
  model: plan for about 200 MB per call.

## Development

```bash
pip install -e ".[dev]"   # needs Rust
pytest
```

`native/tinyasr` is TinyASR's source at a fixed commit (see [NOTICE](https://github.com/jaffarjawed/livekit-plugins-tinyasr/blob/main/NOTICE)),
so that a release always contains the same recognizer.

## License

This package is MIT. It contains TinyASR, which is Apache 2.0, as are its models.
Silero VAD, downloaded with them, is MIT.

Maintained by [Jaffar Jawed](https://github.com/jaffarjawed), who builds
[Botcadence](https://botcadence.com). See also
[livekit-plugins-denoise](https://github.com/jaffarjawed/livekit-plugins-denoise),
self-hosted noise and echo suppression for LiveKit phone calls.
