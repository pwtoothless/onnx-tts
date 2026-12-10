"""Home Assistant compatible Wyoming TTS TCP server."""

from __future__ import annotations

import asyncio
import logging
from functools import partial

from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.error import Error as WyomingError
from wyoming.event import Event
from wyoming.info import Attribution, Describe, Info, TtsProgram, TtsVoice, TtsVoiceSpeaker
from wyoming.server import AsyncEventHandler, AsyncTcpServer
from wyoming.tts import Synthesize

from onnx_tts import __version__
from onnx_tts.config import Settings
from onnx_tts.registry import VoiceNotFoundError, VoiceRegistry

logger = logging.getLogger(__name__)

_SAMPLES_PER_CHUNK = 1024


def build_wyoming_info(registry: VoiceRegistry) -> Info:
    """Construct a Wyoming Info message advertising all discovered voices."""
    voices: list[TtsVoice] = []
    for meta in registry.list_voices():
        speakers = (
            [TtsVoiceSpeaker(name=name) for name in meta.speakers.keys()]
            if meta.speakers
            else None
        )
        voices.append(
            TtsVoice(
                name=meta.id,
                attribution=Attribution(
                    name=meta.engine,
                    url="https://github.com/pwtoothless/onnx-tts",
                ),
                installed=True,
                description=meta.description or meta.id,
                version=__version__,
                languages=[meta.language],
                speakers=speakers,
            )
        )

    return Info(
        tts=[
            TtsProgram(
                name="onnx-tts",
                attribution=Attribution(
                    name="onnx-tts",
                    url="https://github.com/pwtoothless/onnx-tts",
                ),
                installed=True,
                description="CPU-optimized ONNX TTS runtime (Piper & Tiny-TTS)",
                version=__version__,
                voices=voices,
                supports_synthesize_streaming=False,
            )
        ]
    )


class OnnxTtsWyomingHandler(AsyncEventHandler):
    """Handles Wyoming Describe and Synthesize events for a single TCP client."""

    def __init__(
        self,
        registry: VoiceRegistry,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        super().__init__(reader, writer)
        self.registry = registry

    async def handle_event(self, event: Event) -> bool:
        if Describe.is_type(event.type):
            info = build_wyoming_info(self.registry)
            await self.write_event(info.event())
            return True

        if Synthesize.is_type(event.type):
            synth = Synthesize.from_event(event)
            await self._handle_synthesize(synth)
            return True

        logger.debug("Ignoring unsupported Wyoming event type: %s", event.type)
        return True

    async def _handle_synthesize(self, synth: Synthesize) -> None:
        voice_name = synth.voice.name if synth.voice else None
        speaker = synth.voice.speaker if synth.voice else None

        try:
            engine = await asyncio.to_thread(self.registry.get_engine, voice_name)
        except VoiceNotFoundError as exc:
            logger.warning("Wyoming Synthesize failed: %s", exc)
            await self.write_event(
                WyomingError(text=str(exc), code="VoiceNotFoundError").event()
            )
            return

        text = (synth.text or "").strip()
        if not text:
            await self.write_event(
                AudioStart(
                    rate=engine.metadata.sample_rate,
                    width=2,
                    channels=1,
                ).event()
            )
            await self.write_event(AudioStop().event())
            return

        try:
            result = await asyncio.to_thread(
                engine.synthesize,
                text,
                speaker=speaker,
            )
        except Exception as exc:
            logger.exception("Synthesis error in Wyoming handler: %s", exc)
            await self.write_event(
                WyomingError(text=str(exc), code=exc.__class__.__name__).event()
            )
            return

        await self.write_event(
            AudioStart(
                rate=result.sample_rate,
                width=result.sample_width,
                channels=result.channels,
            ).event()
        )

        chunk_bytes = _SAMPLES_PER_CHUNK * result.sample_width * result.channels
        pcm = result.pcm_bytes
        for offset in range(0, len(pcm), chunk_bytes):
            await self.write_event(
                AudioChunk(
                    rate=result.sample_rate,
                    width=result.sample_width,
                    channels=result.channels,
                    audio=pcm[offset : offset + chunk_bytes],
                ).event()
            )

        await self.write_event(AudioStop().event())


async def run_wyoming_server(
    registry: VoiceRegistry,
    settings: Settings,
) -> None:
    """Start the Wyoming TCP server and serve until cancelled."""
    server = AsyncTcpServer(settings.wyoming_host, settings.wyoming_port)
    handler_factory = partial(OnnxTtsWyomingHandler, registry)
    logger.info(
        "Starting Wyoming TTS TCP server on %s:%d",
        settings.wyoming_host,
        settings.wyoming_port,
    )
    await server.run(handler_factory)
