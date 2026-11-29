"""TalksignAvatarPublisher in a real vision_agents Agent (fake edge/LLM/TTS and Talksign API)."""

import asyncio

import numpy as np
import pytest
from talksign import TalksignError
from vision_agents.core import Agent, User
from vision_agents.core.agents.events import UserTurnStartedEvent
from vision_agents.core.utils.video_track import QueuedVideoTrack

from vision_agents.plugins.talksign import TalksignAvatarPublisher

from .conftest import BASE, KEY, H, W, color_of
from .fakes import FakeCall, FakeEdge, FakeLLM, FakeTTS


@pytest.fixture
def frames(monkeypatch):
    out: list[tuple[float, np.ndarray]] = []
    original = QueuedVideoTrack.add_frame

    async def add_frame(self, frame):
        out.append((asyncio.get_running_loop().time(), frame.to_ndarray(format="rgb24")))
        await original(self, frame)

    monkeypatch.setattr(QueuedVideoTrack, "add_frame", add_frame)
    return out


def colors(frames, since=0.0):
    out = []
    for t, img in frames:
        if t >= since:
            assert img.shape == (H, W, 3) and img.dtype == np.uint8
            out.append(color_of(img))
    return out


def runs(cs):
    return [c for i, c in enumerate(cs) if i == 0 or cs[i - 1] != c]


def make_agent(**kw):
    publisher = TalksignAvatarPublisher(
        avatar="arthur",
        language="asl",
        api_key=KEY,
        base_url=BASE,
        width=W,
        height=H,
        source_options={"crossfade_ms": 0},
        **kw,
    )
    edge, tts = FakeEdge(), FakeTTS()
    agent = Agent(
        edge=edge,
        llm=FakeLLM(),
        tts=tts,
        agent_user=User(name="Signer", id="agent"),
        instructions="test",
        processors=[publisher],
    )
    return agent, edge, tts, publisher


async def test_signs_tts_text_and_publishes_video(fake_api, frames):
    agent, edge, tts, publisher = make_agent()
    async with agent.join(FakeCall(), participant_wait_timeout=0):
        await agent.say("Red blue.")
        await asyncio.sleep(0.3)
        await agent.say("Green.")
        await asyncio.sleep(1.5)
    assert edge.published and edge.published[0][1] is publisher.publish_video_track()

    # text reached Echo in order: exactly what the TTS spoke
    assert tts.spoken == ["Red blue.", "Green."]
    assert [t.strip() for t in fake_api.texts] == ["Red blue.", "Green."]

    # audio untouched: the call got the TTS audio (0.1 s per word -> 0.3 s)
    pcm = [p for p in edge.audio_track.written if p.samples is not None and len(p.samples)]
    assert pcm and abs(sum(p.duration for p in pcm) - 0.3) < 0.05

    cs = colors(frames)
    assert len(cs) >= 30
    seq = [c for c in runs(cs) if c in ("red", "blue", "green", "black")]
    assert seq.index("red") < seq.index("blue") < seq.index("green")
    assert seq[-1] == "black"

    # clean shutdown: Agent.close() closed the publisher
    assert publisher._source is None and publisher._video_task is None
    assert publisher.publish_video_track().stopped
    assert publisher._client._http.is_closed


async def test_barge_in_stops_signing(fake_api, frames):
    agent, edge, tts, publisher = make_agent()
    loop = asyncio.get_running_loop()
    async with agent.join(FakeCall(), participant_wait_timeout=0):
        await agent.say(" ".join(["red", "blue"] * 10) + ".")
        await asyncio.sleep(0.8)
        assert publisher.is_signing
        t_int = loop.time()
        # exactly what the flow does when STT reports the user's turn started (barge-in)
        agent.events.send(UserTurnStartedEvent(participant=None))
        await agent._flow.interrupt()
        await asyncio.sleep(0.8)
        assert not publisher.is_signing
    before, after = colors(frames), colors(frames, since=t_int + 0.2)
    assert "red" in before and "blue" in before
    assert after and after[-5:] == ["black"] * 5
    assert after.count("red") + after.count("blue") == 0


async def test_llm_text_source(fake_api, frames):
    from vision_agents.core.llm.events import LLMResponseFinalEvent

    agent, edge, tts, publisher = make_agent(text_source="llm")
    async with agent.join(FakeCall(), participant_wait_timeout=0):
        agent.events.send(LLMResponseFinalEvent(text="Blue red"))
        await asyncio.sleep(0.6)
    assert [t.strip() for t in fake_api.texts] == ["Blue red"]


def test_missing_key_and_bad_source():
    with pytest.raises(TalksignError):
        TalksignAvatarPublisher()
    with pytest.raises(ValueError):
        TalksignAvatarPublisher(api_key=KEY, text_source="audio")  # type: ignore[arg-type]


async def test_avatar_visible_almost_at_once_before_any_reply(fake_api, frames):
    """The idle lookup + download start when the agent joins: the avatar shows within ~0.3 s."""
    agent, edge, tts, publisher = make_agent()
    async with agent.join(FakeCall(), participant_wait_timeout=0):
        await asyncio.sleep(0.8)
    cs = colors(frames)
    assert fake_api.avatar_gets == 1 and fake_api.texts == []
    assert "black" in cs and cs.index("black") <= 9, cs[
        :12
    ]  # <= 0.3 s of plain background at 30 FPS
