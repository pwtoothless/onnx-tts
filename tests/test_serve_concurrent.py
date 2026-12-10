"""Integration test running Wyoming TCP and FastAPI HTTP servers concurrently."""

from __future__ import annotations

import asyncio
import io
import socket
import wave
from pathlib import Path

import httpx
import pytest
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.event import async_read_event, async_write_event
from wyoming.info import Describe, Info
from wyoming.tts import Synthesize

from onnx_tts.config import Settings
from onnx_tts.registry import VoiceRegistry
from onnx_tts.servers.http_server import run_http_server
from onnx_tts.servers.wyoming_server import run_wyoming_server
from tests.conftest import create_toy_piper_model


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.mark.asyncio
async def test_dual_wyoming_and_http_serve_concurrently(tmp_path: Path) -> None:
    voices_dir = tmp_path / "voices"
    create_toy_piper_model(voices_dir, "concurrent_piper", sample_rate=16000, phoneme_type="text")

    wyoming_port = _free_tcp_port()
    http_port = _free_tcp_port()
    settings = Settings(
        voices_dirs=[voices_dir],
        default_voice="concurrent_piper",
        wyoming_host="127.0.0.1",
        wyoming_port=wyoming_port,
        http_host="127.0.0.1",
        http_port=http_port,
        ort_intra_op_threads=1,
        ort_inter_op_threads=1,
    )
    registry = VoiceRegistry(settings)

    wyoming_task = asyncio.create_task(run_wyoming_server(registry, settings))
    http_task = asyncio.create_task(run_http_server(registry, settings))

    try:
        # Wait until HTTP /health is ready
        async with httpx.AsyncClient() as client:
            for _ in range(40):
                try:
                    r = await client.get(f"http://127.0.0.1:{http_port}/health")
                    if r.status_code == 200:
                        break
                except httpx.HTTPError:
                    await asyncio.sleep(0.05)
            else:
                pytest.fail("HTTP server did not become ready in time")

            synth_resp = await client.post(
                f"http://127.0.0.1:{http_port}/synthesize",
                json={"text": "Concurrent HTTP check."},
            )
            assert synth_resp.status_code == 200
            with wave.open(io.BytesIO(synth_resp.content), "rb") as wf:
                assert wf.getframerate() == 16000
                assert wf.getnframes() > 0

        # Query Wyoming on the concurrent TCP port
        reader, writer = await asyncio.open_connection("127.0.0.1", wyoming_port)
        try:
            await async_write_event(Describe().event(), writer)
            ev = await asyncio.wait_for(async_read_event(reader), timeout=5.0)
            assert ev is not None and Info.is_type(ev.type)

            await async_write_event(Synthesize(text="Concurrent Wyoming check.").event(), writer)
            start_ev = await asyncio.wait_for(async_read_event(reader), timeout=5.0)
            assert start_ev is not None and AudioStart.is_type(start_ev.type)
            pcm = bytearray()
            while True:
                chunk_ev = await asyncio.wait_for(async_read_event(reader), timeout=5.0)
                assert chunk_ev is not None
                if AudioChunk.is_type(chunk_ev.type):
                    pcm.extend(AudioChunk.from_event(chunk_ev).audio)
                elif AudioStop.is_type(chunk_ev.type):
                    break
            assert len(pcm) > 0
        finally:
            writer.close()
            await writer.wait_closed()
    finally:
        wyoming_task.cancel()
        http_task.cancel()
        await asyncio.gather(wyoming_task, http_task, return_exceptions=True)
