"""Offline stand-ins for Stream's edge, the LLM and the TTS. The Agent itself is the real one."""

from collections.abc import AsyncIterator
from typing import Any

import numpy as np
from getstream.video.rtc.track_util import AudioFormat, PcmData
from vision_agents.core.agents.conversation import InMemoryConversation
from vision_agents.core.edge.edge_transport import EdgeTransport
from vision_agents.core.edge.types import Connection, User
from vision_agents.core.llm.llm import LLM, LLMResponseDelta, LLMResponseFinal
from vision_agents.core.tts.tts import TTS


class FakeCall:
    id = "call-1"


class FakeConnection(Connection):
    async def close(self) -> None:
        pass

    async def wait_for_participant(self, timeout: float | None = None) -> None:
        pass

    def idle_since(self) -> float:
        return 0.0


class FakeAudioTrack:
    """Records what the agent would send to the call."""

    def __init__(self) -> None:
        self.written: list[PcmData] = []
        self.flushes = 0
        self.id = "audio-1"

    async def write(self, pcm: PcmData, final: bool = False) -> None:
        self.written.append(pcm)

    async def flush(self) -> None:
        self.flushes += 1

    def stop(self) -> None:
        pass


class FakeEdge(EdgeTransport):
    def __init__(self) -> None:
        super().__init__()
        self.audio_track = FakeAudioTrack()
        self.published: list[tuple[Any, Any]] = []

    async def authenticate(self, user: User) -> None:
        pass

    async def create_call(self, call_id: str, **kwargs):
        return FakeCall()

    def create_audio_track(self):
        return self.audio_track

    def open_demo(self, *args, **kwargs):
        pass

    async def join(self, agent, call, **kwargs) -> Connection:
        return FakeConnection()

    async def publish_tracks(self, audio_track, video_track):
        self.published.append((audio_track, video_track))

    async def create_conversation(self, call, user, instructions):
        return InMemoryConversation(instructions, [])

    def add_track_subscriber(self, track_id: str):
        return None

    async def send_custom_event(self, data: dict[str, Any]) -> None:
        pass

    async def close(self) -> None:
        pass


class FakeLLM(LLM):
    async def simple_response(  # type: ignore[override]
        self, text: str, participant=None
    ) -> AsyncIterator[LLMResponseDelta | LLMResponseFinal]:
        raise AssertionError("the LLM is not used in these tests")
        yield  # pragma: no cover


class FakeTTS(TTS):
    """0.1 s of a constant tone per word, at 16 kHz."""

    def __init__(self) -> None:
        super().__init__(provider_name="fake_tts")
        self.spoken: list[str] = []

    async def stream_audio(self, text: str, *args, **kwargs):
        self.spoken.append(text)
        n = 1600 * max(1, len(text.split()))
        return PcmData(
            samples=np.full(n, 1000, dtype=np.int16),
            sample_rate=16000,
            format=AudioFormat.S16,
            channels=1,
        )

    async def stop_audio(self) -> None:
        pass
