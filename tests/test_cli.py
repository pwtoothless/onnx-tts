"""Tests for the onnx-tts CLI entrypoint."""

from __future__ import annotations

import json
import wave
from pathlib import Path

from onnx_tts.cli import main
from tests.conftest import create_toy_piper_model


def test_cli_list_voices_and_speak(tmp_path: Path, capsys) -> None:
    voices_dir = tmp_path / "voices"
    create_toy_piper_model(voices_dir, "cli_piper", sample_rate=16000, phoneme_type="text")
    out_wav = tmp_path / "out" / "hello.wav"

    rc_list = main(["list-voices", "--voices-dir", str(voices_dir), "--json"])
    assert rc_list == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert any(v["id"] == "cli_piper" for v in data["voices"])

    rc_speak = main(
        [
            "speak",
            "--voices-dir",
            str(voices_dir),
            "--voice",
            "cli_piper",
            "--text",
            "Hello CLI",
            "--out",
            str(out_wav),
        ]
    )
    assert rc_speak == 0
    assert out_wav.is_file()
    with wave.open(str(out_wav), "rb") as wf:
        assert wf.getframerate() == 16000
        assert wf.getnframes() > 0
