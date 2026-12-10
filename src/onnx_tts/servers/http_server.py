"""FastAPI HTTP REST server for ONNX TTS."""

from __future__ import annotations

import asyncio
import logging
from typing import Literal

import onnxruntime as ort
import uvicorn
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from onnx_tts import __version__
from onnx_tts.config import Settings
from onnx_tts.engines.phonemizer import PhonemizerError
from onnx_tts.registry import VoiceNotFoundError, VoiceRegistry

logger = logging.getLogger(__name__)


class SynthesizeRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Text to synthesize into speech")
    voice: str | None = Field(default=None, description="Voice ID; defaults to configured default")
    speaker: str | int | None = Field(default=None, description="Speaker name or ID for multi-speaker voices")
    length_scale: float | None = Field(default=None, gt=0.0, le=5.0, description="Duration multiplier (>1 slower, <1 faster)")
    noise_scale: float | None = Field(default=None, ge=0.0, le=5.0, description="Generator noise scale")
    noise_w: float | None = Field(default=None, ge=0.0, le=5.0, description="Phoneme width noise")
    response_format: Literal["wav", "pcm"] = Field(default="wav", description="Audio output format")


class OpenAISpeechRequest(BaseModel):
    model: str = Field(default="onnx-tts", description="Model identifier")
    input: str = Field(..., min_length=1, description="Text to synthesize")
    voice: str = Field(default="default", description="Voice ID or 'default'")
    speed: float = Field(default=1.0, ge=0.25, le=4.0, description="Playback speed multiplier")
    response_format: str = Field(default="wav", description="Supported formats: wav, pcm")
    speaker: str | int | None = Field(default=None, description="Optional speaker name or ID")


def create_app(registry: VoiceRegistry, settings: Settings) -> FastAPI:
    """Create the FastAPI application wired to the shared VoiceRegistry."""
    app = FastAPI(
        title="onnx-tts",
        version=__version__,
        description="CPU-optimized ONNX Text-to-Speech runtime (Piper & Tiny-TTS)",
    )

    @app.get("/health")
    async def health() -> dict[str, object]:
        voices = registry.list_voices()
        return {
            "status": "ok",
            "version": __version__,
            "voices_count": len(voices),
            "default_voice": registry.default_voice_id,
            "ort_providers": ort.get_available_providers(),
            "wyoming_enabled": settings.enable_wyoming,
            "wyoming_port": settings.wyoming_port,
        }

    @app.get("/voices")
    async def list_voices() -> dict[str, object]:
        voices = [
            {
                "id": v.id,
                "engine": v.engine,
                "language": v.language,
                "sample_rate": v.sample_rate,
                "speakers": v.speakers,
                "num_speakers": v.num_speakers,
                "quantized": v.quantized,
                "description": v.description,
            }
            for v in registry.list_voices()
        ]
        return {
            "default_voice": registry.default_voice_id,
            "voices": voices,
        }

    @app.post("/voices/reload")
    async def reload_voices() -> dict[str, object]:
        voices = await asyncio.to_thread(registry.refresh)
        return {
            "status": "reloaded",
            "voices_count": len(voices),
            "default_voice": registry.default_voice_id,
            "voices": [v.id for v in voices],
        }

    async def _run_synthesis(
        *,
        text: str,
        voice: str | None,
        speaker: str | int | None,
        length_scale: float | None,
        noise_scale: float | None,
        noise_w: float | None,
        response_format: str,
    ) -> Response:
        cleaned = text.strip()
        if not cleaned:
            raise HTTPException(status_code=422, detail="Input text must not be empty.")

        try:
            engine = await asyncio.to_thread(registry.get_engine, voice)
        except VoiceNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        try:
            result = await asyncio.to_thread(
                engine.synthesize,
                cleaned,
                speaker=speaker,
                length_scale=length_scale,
                noise_scale=noise_scale,
                noise_w=noise_w,
            )
        except PhonemizerError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Synthesis failed: %s", exc)
            raise HTTPException(status_code=500, detail=f"Synthesis failed: {exc}") from exc

        headers = {
            "X-Voice-Id": engine.metadata.id,
            "X-Sample-Rate": str(result.sample_rate),
            "X-Sample-Width": str(result.sample_width),
            "X-Channels": str(result.channels),
        }
        if response_format == "pcm":
            return Response(
                content=result.pcm_bytes,
                media_type="audio/pcm",
                headers=headers,
            )
        return Response(
            content=result.to_wav_bytes(),
            media_type="audio/wav",
            headers=headers,
        )

    @app.post("/synthesize")
    async def synthesize(req: SynthesizeRequest) -> Response:
        return await _run_synthesis(
            text=req.text,
            voice=req.voice,
            speaker=req.speaker,
            length_scale=req.length_scale,
            noise_scale=req.noise_scale,
            noise_w=req.noise_w,
            response_format=req.response_format,
        )

    @app.post("/v1/audio/speech")
    async def openai_speech(req: OpenAISpeechRequest) -> Response:
        fmt = req.response_format.lower().strip()
        if fmt not in {"wav", "pcm"}:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported response_format {req.response_format!r}. Supported: 'wav', 'pcm'.",
            )
        requested_voice = None if req.voice.strip().lower() in {"", "default"} else req.voice
        length_scale = 1.0 / req.speed
        return await _run_synthesis(
            text=req.input,
            voice=requested_voice,
            speaker=req.speaker,
            length_scale=length_scale,
            noise_scale=None,
            noise_w=None,
            response_format=fmt,
        )

    return app


async def run_http_server(registry: VoiceRegistry, settings: Settings) -> None:
    """Start the FastAPI server via uvicorn inside the caller's asyncio loop."""
    app = create_app(registry, settings)
    config = uvicorn.Config(
        app=app,
        host=settings.http_host,
        port=settings.http_port,
        log_level=settings.log_level.lower(),
        access_log=True,
    )
    server = uvicorn.Server(config)
    # Prevent uvicorn from hijacking signal handlers when running alongside Wyoming
    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
    logger.info(
        "Starting HTTP REST server on http://%s:%d",
        settings.http_host,
        settings.http_port,
    )
    await server.serve()
