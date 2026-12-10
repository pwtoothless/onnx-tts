"""Tests for the Home Assistant Wyoming TCP protocol server."""

from __future__ import annotations

import asyncio
from functools import partial
from pathlib import Path

import pytest
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.error import Error as WyomingError
from wyoming.event import async_read_event, async_write_event
from wyoming.info import Describe, Info
from wyoming.tts import Synthesize, SynthesizeVoice

from onnx_tts.registry import VoiceRegistry
from onnx_tts.servers.wyoming_server import OnnxTtsWyomingHandler
from tests.conftest import create_toy_piper_model, create_toy_tiny_tts_dir, make_settings


@pytest.mark.asyncio
async def test_wyoming_describe_and_synthesize_over_tcp(tmp_path: Path) -> None:
    voices_dir = tmp_path / "voices"
    create_toy_piper_model(
        voices_dir, "piper_wyoming", sample_rate=16000, phoneme_type="text", multi_speaker=True
    )
    create_toy_tiny_tts_dir(voices_dir, "tiny_wyoming", sample_rate=44100)
    settings = make_settings([voices_dir], default_voice="piper_wyoming")
    registry = VoiceRegistry(settings)

    async def _client_cb(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        handler = OnnxTtsWyomingHandler(registry, reader, writer)
        await handler.run()

    server = await asyncio.start_server(_client_cb, host="127.0.0.1", port=0)
    port = server.sockets[0].getsockname()[1]

    try:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        try:
            # 1. Describe -> Info
            await async_write_event(Describe().event(), writer)
            event = await asyncio.wait_for(async_read_event(reader), timeout=5.0)
            assert event is not None
            assert Info.is_type(event.type)
            info = Info.from_event(event)
            assert len(info.tts) == 1
            voice_names = {v.name for v in info.tts[0].voices}
            assert voice_names == {"piper_wyoming", "tiny_wyoming"}

            piper_info = next(v for v in info.tts[0].voices if v.name == "piper_wyoming")
            assert [s.name for s in (piper_info.speakers or [])] == ["alice", "bob"]

            # 2. Synthesize default Piper voice -> AudioStart, AudioChunk..., AudioStop
            await async_write_event(
                Synthesize(
                    text="Hello Home Assistant.",
                    voice=SynthesizeVoice(name="piper_wyoming", speaker="bob"),
                ).event(),
                writer,
            )
            start_ev = await asyncio.wait_for(async_read_event(reader), timeout=5.0)
            assert start_ev is not None and AudioStart.is_type(start_ev.type)
            start = AudioStart.from_event(start_ev)
            assert start.rate == 16000
            assert start.width == 2
            assert start.channels == 1

            pcm_parts: list[bytes] = []
            while True:
                ev = await asyncio.wait_for(async_read_event(reader), timeout=5.0)
                assert ev is not None
                if AudioChunk.is_type(ev.type):
                    pcm_parts.append(AudioChunk.from_event(ev).audio)
                elif AudioStop.is_type(ev.type):
                    break
                else:
                    pytest.fail(f"Unexpected Wyoming event: {ev.type}")
            assert len(b"".join(pcm_parts)) > 0

            # 3. Synthesize Tiny-TTS voice
            await async_write_event(
                Synthesize(
                    text="Testing Tiny TTS.",
                    voice=SynthesizeVoice(name="tiny_wyoming"),
                ).event(),
                writer,
            )
            tiny_start = AudioStart.from_event(
                await asyncio.wait_for(async_read_event(reader), timeout=5.0)
            )
            assert tiny_start.rate == 44100
            tiny_pcm: list[bytes] = []
            while True:
                ev = await asyncio.wait_for(async_read_event(reader), timeout=5.0)
                assert ev is not None
                if AudioChunk.is_type(ev.type):
                    tiny_pcm.append(AudioChunk.from_event(ev).audio)
                elif AudioStop.is_type(ev.type):
                    break
            assert len(b"".join(tiny_pcm)) > 0

            # 4. Unknown voice emits Wyoming Error without dropping connection
            await async_write_event(
                Synthesize(
                    text="Fail gracefully.",
                    voice=SynthesizeVoice(name="missing_voice"),
                ).event(),
                writer,
            )
            err_ev = await asyncio.wait_for(async_read_event(reader), timeout=5.0)
            assert err_ev is not None and WyomingError.is_type(err_ev.type)
        finally:
            writer.close()
            await writer.wait_closed()
    finally:
        server.close()
        await server.wait_closed()
