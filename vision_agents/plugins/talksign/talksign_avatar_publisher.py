# Copyright 2026 Talksign
# SPDX-License-Identifier: Apache-2.0
"""Talksign avatar publisher: an Echo 2.0 avatar that signs the agent's replies."""

import asyncio
import contextlib
import logging
from typing import TYPE_CHECKING, Any, Literal

import av
from vision_agents.core.agents.events import AgentTurnEndedEvent, UserTurnStartedEvent
from vision_agents.core.llm.events import LLMResponseFinalEvent
from vision_agents.core.processors import VideoPublisher
from vision_agents.core.tts.events import TTSSynthesisStartEvent
from vision_agents.core.utils.video_track import QueuedVideoTrack

from talksign import AsyncTalksign
from talksign.video import EchoFrameSource

if TYPE_CHECKING:
    from vision_agents.core import Agent

logger = logging.getLogger(__name__)

TextSource = Literal["auto", "tts", "llm"]


class TalksignAvatarPublisher(VideoPublisher):
    """Publishes a Talksign Echo 2.0 avatar that signs the agent's replies.

    Add it as a processor: ``Agent(..., processors=[TalksignAvatarPublisher()])``.
    The agent's outbound video becomes the signing avatar (idle loop between answers);
    the agent's voice is untouched. Text comes from ``TTSSynthesisStartEvent`` (what the
    TTS is about to speak), or from ``LLMResponseFinalEvent`` for realtime LLMs without TTS.
    When the user barges in (user turn starts, or the agent turn ends interrupted), signing
    stops at once and the avatar returns to idle.
    """

    name = "talksign_avatar"

    def __init__(
        self,
        avatar: str = "arthur",
        language: str = "asl",
        api_key: str | None = None,
        base_url: str | None = None,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        text_source: TextSource = "auto",
        client: AsyncTalksign | None = None,
        source_options: dict[str, Any] | None = None,
    ):
        """Initialize the Talksign avatar publisher.

        Args:
            avatar: Talksign avatar id, e.g. ``"arthur"``.
            language: Sign language, e.g. ``"asl"``.
            api_key: Talksign API key. Uses the TALKSIGN_API_KEY env var if not provided.
            base_url: Talksign API base URL. Uses TALKSIGN_BASE_URL or the public API.
            width: Output video width in pixels (even).
            height: Output video height in pixels (even).
            fps: Output video frame rate.
            text_source: ``"tts"`` signs the text sent to TTS, ``"llm"`` signs final LLM
                responses, ``"auto"`` uses TTS when the agent has one, else the LLM.
            client: An existing ``talksign.AsyncTalksign`` client (not closed by the publisher).
            source_options: Extra ``talksign.video.EchoFrameSource`` options.
        """
        super().__init__()
        if text_source not in ("auto", "tts", "llm"):
            raise ValueError('text_source must be "auto", "tts" or "llm"')
        self.avatar = avatar
        self.language = language
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.text_source: TextSource = text_source
        self._own_client = client is None
        self._client = client or AsyncTalksign(api_key=api_key, base_url=base_url)
        self._source_options = dict(source_options or {})
        self._track = QueuedVideoTrack(
            width=self.width, height=self.height, fps=self.fps, max_queue_size=self.fps
        )
        self._source: EchoFrameSource | None = None
        self._video_task: asyncio.Task[None] | None = None
        self._closed = False

    @property
    def is_signing(self) -> bool:
        """True while a sign is playing or queued."""
        return self._source is not None and self._source.is_signing

    def publish_video_track(self) -> QueuedVideoTrack:
        """Return the video track with the signing avatar."""
        return self._track

    def attach_agent(self, agent: "Agent") -> None:
        """Listen to the agent's speech text and turn events."""
        source = self.text_source
        if source == "auto":
            source = "tts" if agent.tts is not None else "llm"

        if source == "tts":

            @agent.events.subscribe
            async def _on_tts_text(event: TTSSynthesisStartEvent):
                self._sign(event.text)

        else:

            @agent.events.subscribe
            async def _on_llm_text(event: LLMResponseFinalEvent):
                self._sign(event.text)

        @agent.events.subscribe
        async def _on_barge_in(event: UserTurnStartedEvent | AgentTurnEndedEvent):
            # The user starting to talk is a barge-in (the agent interrupts itself on it);
            # realtime LLMs also report an interrupted agent turn.
            if isinstance(event, UserTurnStartedEvent) or event.interrupted:
                self.interrupt()

    def _sign(self, text: str | None) -> None:
        if self._source is None or self._closed or not text or not text.strip():
            return
        self._source.push_text(text if text[-1:].isspace() else text + " ")
        self._source.flush()

    def interrupt(self) -> None:
        """Stop signing now and return to the idle loop."""
        if self._source is not None:
            self._source.interrupt()

    async def start(self) -> None:
        """Open the Echo stream and start publishing frames. Called by the Agent on join."""
        if self._source is not None or self._closed:
            return
        self._source = EchoFrameSource.from_client(
            self._client,
            avatar=self.avatar,
            language=self.language,
            width=self.width,
            height=self.height,
            fps=self.fps,
            **self._source_options,
        )
        self._source.start()  # idle lookup + download now, so the avatar shows within ~0.3 s
        self._video_task = asyncio.create_task(self._run(), name="talksign_avatar_video")

    async def _run(self) -> None:
        assert self._source is not None
        try:
            async for image in self._source:
                await self._track.add_frame(av.VideoFrame.from_ndarray(image, format="rgb24"))
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Talksign avatar video stopped")

    async def close(self) -> None:
        """Stop the video, close the Echo stream and release resources."""
        if self._closed:
            return
        self._closed = True
        if self._video_task is not None:
            self._video_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._video_task
            self._video_task = None
        if self._source is not None:
            with contextlib.suppress(Exception):
                await self._source.aclose()
            self._source = None
        self._track.stop()
        if self._own_client:
            with contextlib.suppress(Exception):
                await self._client.aclose()
