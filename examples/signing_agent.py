# Copyright 2026 Talksign
# SPDX-License-Identifier: Apache-2.0
"""A Vision Agents voice agent whose replies are also signed in ASL by a Talksign Echo 2.0 avatar.

pip install "vision-agents[getstream,gemini,deepgram,elevenlabs]" vision-agents-plugins-talksign
export STREAM_API_KEY=... STREAM_API_SECRET=... GOOGLE_API_KEY=... DEEPGRAM_API_KEY=...
export ELEVENLABS_API_KEY=... TALKSIGN_API_KEY=...
python signing_agent.py
"""

import asyncio
from uuid import uuid4

from vision_agents.core import Agent, User

from vision_agents.plugins import deepgram, elevenlabs, gemini, getstream, talksign


async def main() -> None:
    agent = Agent(
        edge=getstream.Edge(),
        agent_user=User(name="Signing Assistant", id="agent"),
        instructions="You're a friendly assistant. Keep answers short and plain.",
        llm=gemini.LLM(),
        tts=elevenlabs.TTS(),
        stt=deepgram.STT(),
        processors=[talksign.TalksignAvatarPublisher(avatar="arthur", language="asl")],
    )

    call = await agent.create_call("default", str(uuid4()))

    async with agent.join(call):
        await agent.simple_response("Say hello and offer your help.")
        await agent.finish()


if __name__ == "__main__":
    asyncio.run(main())
