"""A LiveKit voice agent that hears with TinyASR, on your own CPU.

    python examples/agent.py download-files
    python examples/agent.py dev

The LLM and TTS are ordinary and meant to be swapped for the ones you use.
"""

from __future__ import annotations

from livekit.agents import Agent, AgentServer, AgentSession, JobContext, JobProcess, cli
from livekit.plugins import tinyasr

LANGUAGE = "en"


def setup(proc: JobProcess) -> None:
    # Loads the model before a call is accepted, once per process.
    tinyasr.load(LANGUAGE)


server = AgentServer(setup_fnc=setup)


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    session = AgentSession(
        stt=tinyasr.STT(language=LANGUAGE, keyterms=["Botcadence"]),
        llm="openai/gpt-4o-mini",
        tts="cartesia/sonic-2",
        # TinyASR decides when the caller has finished. Only for English, Spanish, Italian,
        # Portuguese, Russian and Ukrainian: leave this out for other languages.
        turn_handling={"turn_detection": "stt"},
    )
    await session.start(agent=Agent(instructions="You are a helpful assistant."), room=ctx.room)
    await session.generate_reply(instructions="Greet the caller and offer to help.")


if __name__ == "__main__":
    cli.run_app(server)
