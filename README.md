# Talksign Avatar Plugin for Vision Agents

A [Talksign](https://talksign.co) sign language avatar for [Vision Agents](https://visionagents.ai/):
an **Echo 2.0** avatar signs your agent's replies in ASL, while the agent's voice still plays.

```bash
pip install vision-agents-plugins-talksign   # then: Agent(..., processors=[talksign.TalksignAvatarPublisher()])
```

## Features

- The agent's outbound video becomes the signing avatar (1280x720, 30 FPS by default), with an idle loop between answers
- Signs exactly what the TTS speaks (`TTSSynthesisStartEvent`); final LLM text for realtime LLMs without TTS
- Voice is untouched: works next to any TTS provider or realtime LLM
- Stops signing and returns to idle when the user barges in
- Sign → text (Palm) is coming soon

## Quick Start

```python
from vision_agents.core import Agent, User
from vision_agents.plugins import deepgram, elevenlabs, gemini, getstream, talksign

agent = Agent(
    edge=getstream.Edge(),
    agent_user=User(name="Signing Assistant", id="agent"),
    instructions="You're a friendly assistant.",
    llm=gemini.LLM(),
    tts=elevenlabs.TTS(),
    stt=deepgram.STT(),
    processors=[talksign.TalksignAvatarPublisher(avatar="arthur", language="asl")],
)
```

Full example: [`examples/signing_agent.py`](examples/signing_agent.py).

## Configuration

```bash
TALKSIGN_API_KEY=your_talksign_api_key   # from https://developer.talksign.co
```

```python
talksign.TalksignAvatarPublisher(
    avatar="arthur",  # Talksign avatar id
    language="asl",  # sign language
    api_key=None,  # or TALKSIGN_API_KEY
    width=1280,
    height=720,
    fps=30,
    text_source="auto",  # "tts" | "llm" | "auto" (TTS when the agent has one)
    client=None,  # reuse a talksign.AsyncTalksign
    source_options=None,  # extra talksign.video.EchoFrameSource options
)
```

## Requirements

- Python 3.10+, Vision Agents 0.6.9+ (tested with 0.6.9)
- Talksign API key; Stream account for video calls

## Development

```bash
pip install -e ../talksign-python[video] -e ".[dev]"
pytest   # offline: a fake Talksign API, fake edge/LLM/TTS, the real Agent
```

## License

Apache-2.0
