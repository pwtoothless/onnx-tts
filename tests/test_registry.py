"""Tests for VoiceRegistry discovery, priority, refresh, and resolution."""

from __future__ import annotations

from pathlib import Path

import pytest

from onnx_tts.registry import VoiceNotFoundError, VoiceRegistry
from tests.conftest import create_toy_piper_model, create_toy_tiny_tts_dir, make_settings


def test_registry_discovers_piper_and_tiny_tts(tmp_path: Path) -> None:
    voices_dir = tmp_path / "voices"
    create_toy_piper_model(voices_dir, "en_US-toy-low")
    create_toy_piper_model(voices_dir / "nested", "en_GB-nested-medium", multi_speaker=True)
    create_toy_tiny_tts_dir(voices_dir, "my_tiny_voice")

    # Incomplete Piper (missing .onnx.json) should be ignored
    (voices_dir / "orphan.onnx").write_bytes(b"not-a-model")
    # Incomplete Tiny-TTS (only 2 of 4 files) should be ignored
    incomplete_tiny = voices_dir / "broken_tiny"
    incomplete_tiny.mkdir()
    (incomplete_tiny / "text_encoder.onnx").write_bytes(b"x")
    (incomplete_tiny / "flow.onnx").write_bytes(b"x")

    registry = VoiceRegistry(make_settings([voices_dir]))
    voices = {v.id: v for v in registry.list_voices()}

    assert set(voices.keys()) == {"en_US-toy-low", "en_GB-nested-medium", "my_tiny_voice"}
    assert voices["en_US-toy-low"].engine == "piper"
    assert voices["en_GB-nested-medium"].engine == "piper"
    assert voices["en_GB-nested-medium"].speakers == {"alice": 0, "bob": 1}
    assert voices["my_tiny_voice"].engine == "tiny_tts"
    assert voices["my_tiny_voice"].sample_rate == 44100


def test_registry_directory_priority_and_default_voice(tmp_path: Path) -> None:
    user_dir = tmp_path / "user_voices"
    bundled_dir = tmp_path / "bundled_voices"

    create_toy_piper_model(user_dir, "shared_voice", sample_rate=22050)
    create_toy_piper_model(bundled_dir, "shared_voice", sample_rate=16000)
    create_toy_piper_model(bundled_dir, "en_US-lessac-low", sample_rate=16000)

    registry = VoiceRegistry(make_settings([user_dir, bundled_dir], default_voice="shared_voice"))
    assert registry.default_voice_id == "shared_voice"
    assert registry.get_metadata("shared_voice").sample_rate == 22050
    assert registry.resolve_voice_id("SHARED_VOICE") == "shared_voice"


def test_registry_refresh_and_missing_voice(tmp_path: Path) -> None:
    voices_dir = tmp_path / "voices"
    voices_dir.mkdir()

    registry = VoiceRegistry(make_settings([voices_dir]))
    assert registry.list_voices() == []
    with pytest.raises(VoiceNotFoundError):
        registry.resolve_voice_id()

    create_toy_piper_model(voices_dir, "added_later")
    registry.refresh()
    assert [v.id for v in registry.list_voices()] == ["added_later"]
    assert registry.resolve_voice_id() == "added_later"

    with pytest.raises(VoiceNotFoundError):
        registry.resolve_voice_id("does_not_exist")
