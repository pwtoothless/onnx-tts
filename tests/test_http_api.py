"""Tests for the FastAPI HTTP REST server endpoints."""

from __future__ import annotations

import io
import wave
from pathlib import Path

from fastapi.testclient import TestClient

from onnx_tts.registry import VoiceRegistry
from onnx_tts.servers.http_server import create_app
from tests.conftest import create_toy_piper_model, create_toy_tiny_tts_dir, make_settings


def _build_test_client(tmp_path: Path) -> tuple[TestClient, Path]:
    voices_dir = tmp_path / "voices"
    create_toy_piper_model(voices_dir, "piper_test", sample_rate=16000, phoneme_type="text")
    create_toy_tiny_tts_dir(voices_dir, "tiny_test", sample_rate=44100)
    settings = make_settings([voices_dir], default_voice="piper_test")
    registry = VoiceRegistry(settings)
    app = create_app(registry, settings)
    return TestClient(app), voices_dir


def test_http_health_and_voices(tmp_path: Path) -> None:
    client, _ = _build_test_client(tmp_path)

    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["voices_count"] == 2
    assert data["default_voice"] == "piper_test"
    assert "CPUExecutionProvider" in data["ort_providers"]

    v_resp = client.get("/voices")
    assert v_resp.status_code == 200
    v_data = v_resp.json()
    ids = {v["id"]: v for v in v_data["voices"]}
    assert set(ids.keys()) == {"piper_test", "tiny_test"}
    assert ids["piper_test"]["engine"] == "piper"
    assert ids["tiny_test"]["engine"] == "tiny_tts"


def test_http_synthesize_wav_and_pcm(tmp_path: Path) -> None:
    client, _ = _build_test_client(tmp_path)

    # Default voice (Piper, WAV)
    resp = client.post("/synthesize", json={"text": "Hello HTTP world!"})
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "audio/wav"
    assert resp.headers["x-voice-id"] == "piper_test"
    with wave.open(io.BytesIO(resp.content), "rb") as wf:
        assert wf.getframerate() == 16000
        assert wf.getnframes() > 0

    # Explicit Tiny-TTS voice (PCM)
    pcm_resp = client.post(
        "/synthesize",
        json={"text": "Testing Tiny TTS.", "voice": "tiny_test", "response_format": "pcm"},
    )
    assert pcm_resp.status_code == 200
    assert pcm_resp.headers["content-type"] == "audio/pcm"
    assert pcm_resp.headers["x-sample-rate"] == "44100"
    assert len(pcm_resp.content) > 0


def test_http_openai_speech_and_errors(tmp_path: Path) -> None:
    client, voices_dir = _build_test_client(tmp_path)

    resp = client.post(
        "/v1/audio/speech",
        json={
            "model": "onnx-tts",
            "input": "OpenAI speech endpoint test.",
            "voice": "default",
            "speed": 0.25,
            "response_format": "wav",
        },
    )
    assert resp.status_code == 200
    assert resp.content[:4] == b"RIFF"

    bad_fmt = client.post(
        "/v1/audio/speech",
        json={"input": "hello", "response_format": "mp3"},
    )
    assert bad_fmt.status_code == 400

    missing_voice = client.post(
        "/synthesize",
        json={"text": "hello", "voice": "nonexistent"},
    )
    assert missing_voice.status_code == 404

    empty_text = client.post("/synthesize", json={"text": "   "})
    assert empty_text.status_code == 422

    # Reload after adding a new voice
    create_toy_piper_model(voices_dir, "added_voice", phoneme_type="text")
    reload_resp = client.post("/voices/reload")
    assert reload_resp.status_code == 200
    assert reload_resp.json()["voices_count"] == 3
    assert "added_voice" in reload_resp.json()["voices"]
