"""Unit and integration tests for PiperOnnxEngine and phonemization."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from onnx_tts.engines.phonemizer import (
    EspeakPhonemizer,
    PhonemizerError,
    _find_espeak_cli,
    _find_libespeak,
    _phonemize_with_cli,
    _phonemize_with_ctypes,
)
from onnx_tts.engines.piper import PiperOnnxEngine
from tests.conftest import create_toy_piper_model, make_settings

BUNDLED_ONNX = Path(__file__).resolve().parents[1] / "voices" / "en_US-lessac-low.onnx"
BUNDLED_JSON = Path(f"{BUNDLED_ONNX}.json")

HAS_ESPEAK = (_find_libespeak() is not None) or (_find_espeak_cli() is not None)


class StubPhonemizer:
    """Deterministic IPA phonemizer stub for environments without espeak-ng."""

    def phonemize(self, text: str, voice: str = "en-us") -> list[list[str]]:
        # Map simple English words to valid IPA chars present in en_US-lessac-low.onnx.json
        return [list("həloʊ wɜːld.")]


def test_piper_phonemes_to_ids_and_text_synthesis(tmp_path: Path) -> None:
    onnx_path, json_path = create_toy_piper_model(
        tmp_path, "text_piper", sample_rate=16000, phoneme_type="text", multi_speaker=True
    )
    engine = PiperOnnxEngine(onnx_path, json_path, make_settings([tmp_path]))

    ids = engine.phonemes_to_ids(["a", "b", "unknown_symbol"])
    # Expect: ^(1), _(0), a(10), _(0), b(11), _(0), $(2)
    assert ids == [1, 0, 10, 0, 11, 0, 2]

    res = engine.synthesize("Hello world!", speaker="bob")
    assert res.sample_rate == 16000
    assert res.sample_width == 2
    assert res.channels == 1
    assert len(res.pcm_bytes) > 0
    wav_bytes = res.to_wav_bytes()
    assert wav_bytes[:4] == b"RIFF"
    assert wav_bytes[8:12] == b"WAVE"


def test_piper_speaker_validation_and_empty_text(tmp_path: Path) -> None:
    onnx_path, json_path = create_toy_piper_model(
        tmp_path, "multi_piper", phoneme_type="text", multi_speaker=True
    )
    engine = PiperOnnxEngine(onnx_path, json_path, make_settings([tmp_path]))

    empty = engine.synthesize("   ")
    assert empty.pcm_bytes == b""

    with pytest.raises(ValueError):
        engine.synthesize("Hello", speaker="nonexistent_speaker")

    with pytest.raises(ValueError):
        engine.synthesize("Hello", speaker=99)


@pytest.mark.skipif(not BUNDLED_ONNX.is_file(), reason="Bundled voice file missing")
def test_bundled_piper_onnx_inference_with_stub_phonemizer() -> None:
    engine = PiperOnnxEngine(
        BUNDLED_ONNX,
        BUNDLED_JSON,
        make_settings([BUNDLED_ONNX.parent]),
        phonemizer=StubPhonemizer(),
    )
    result = engine.synthesize("Hello world.")
    assert result.sample_rate == 16000
    assert result.num_frames > 1000
    assert result.to_wav_bytes()[:4] == b"RIFF"


@pytest.mark.skipif(
    not (HAS_ESPEAK and BUNDLED_ONNX.is_file()),
    reason="espeak-ng not installed in local environment",
)
def test_bundled_piper_live_espeak_synthesis() -> None:
    engine = PiperOnnxEngine(
        BUNDLED_ONNX,
        BUNDLED_JSON,
        make_settings([BUNDLED_ONNX.parent]),
    )
    result = engine.synthesize("Hello from ONNX TTS! Everything works on CPU.")
    assert result.sample_rate == 16000
    assert result.duration_seconds > 0.5
    assert result.to_wav_bytes()[:4] == b"RIFF"


def test_espeak_ctypes_and_cli_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    import ctypes

    class FakeLib:
        def __init__(self) -> None:
            self.voice: bytes | None = None

        def espeak_SetVoiceByName(self, name: bytes) -> int:
            self.voice = name
            return 0 if name == b"en-us" else -1

        def espeak_TextToPhonemes(self, ptr_ref, textmode: int, phonememode: int) -> bytes:
            ptr = ptr_ref._obj
            chunk = ctypes.string_at(ptr.value).decode("utf-8")
            # Advance to next exclamation/period or end of string
            idx = chunk.find("!")
            if idx != -1:
                clause = chunk[: idx + 1]
                ptr.value += len(clause.encode("utf-8"))
                return "həloʊ".encode("utf-8")
            ptr.value = None
            return "haʊ ɑːɹ juː".encode("utf-8")

    sentences = _phonemize_with_ctypes(FakeLib(), 'Hello! "How are you?"', "en_US")
    assert len(sentences) == 2
    assert sentences[0][-1] == "!"
    assert sentences[1][-1] == "?"

    calls: list[list[str]] = []

    def fake_run(cmd, input, capture_output, text, encoding, errors, check):
        calls.append(cmd)
        v = cmd[cmd.index("-v") + 1]

        class Proc:
            def __init__(self, rc: int, out: str, err: str) -> None:
                self.returncode = rc
                self.stdout = out
                self.stderr = err

        if v == "en_US":
            return Proc(1, "", "Voice not found")
        return Proc(0, "həloʊ", "")

    monkeypatch.setattr("onnx_tts.engines.phonemizer.subprocess.run", fake_run)
    cli_res = _phonemize_with_cli("espeak-ng", 'Hello! "World?"', "en_US")
    assert len(cli_res) == 2
    assert cli_res[0][-1] == "!"
    assert cli_res[1][-1] == "?"
    assert any("en-us" in c for c in calls)


def test_piper_close_and_trailing_unmapped_sentence(tmp_path: Path) -> None:
    onnx_path, json_path = create_toy_piper_model(tmp_path, "close_piper", phoneme_type="text")

    class EmptySecondSentencePhonemizer:
        def phonemize(self, text: str, voice: str = "en-us") -> list[list[str]]:
            return [list("abc."), []]

    engine = PiperOnnxEngine(
        onnx_path,
        json_path,
        make_settings([tmp_path]),
        phonemizer=EmptySecondSentencePhonemizer(),
    )
    res_with_empty = engine.synthesize("abc. ???")

    class SingleSentencePhonemizer:
        def phonemize(self, text: str, voice: str = "en-us") -> list[list[str]]:
            return [list("abc.")]

    engine2 = PiperOnnxEngine(
        onnx_path,
        json_path,
        make_settings([tmp_path]),
        phonemizer=SingleSentencePhonemizer(),
    )
    res_single = engine2.synthesize("abc.")
    assert len(res_with_empty.pcm_bytes) == len(res_single.pcm_bytes)

    engine.close()
    with pytest.raises(RuntimeError, match="closed"):
        engine.synthesize("abc")
