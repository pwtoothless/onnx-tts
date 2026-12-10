"""Tests for dataset preparation script validation and edge cases."""

from __future__ import annotations

import importlib.util
import wave
from pathlib import Path

import numpy as np
import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "prepare_dataset.py"
_SPEC = importlib.util.spec_from_file_location("prepare_dataset", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
prep_mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(prep_mod)


def _write_pcm_wav(path: Path, sr: int = 22050, seconds: float = 1.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = (np.sin(np.linspace(0, 200, int(sr * seconds))) * 8000).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())


def test_prepare_dataset_mocked_ffmpeg_handles_valid_and_invalid_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "prepared"
    _write_pcm_wav(raw_dir / "utt1.wav", sr=22050, seconds=1.2)
    _write_pcm_wav(raw_dir / "short.wav", sr=22050, seconds=0.1)

    meta = tmp_path / "metadata.csv"
    meta.write_text(
        "utt1|Raw text|Normalized text.\n"
        "short|Too short clip.\n"
        "missing|Missing audio clip.\n"
        "utt1|\n"
        "malformed_line_without_pipe\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(prep_mod, "_check_ffmpeg", lambda: "ffmpeg")

    def fake_run(cmd, capture_output=True, text=True, check=False):
        src = Path(cmd[cmd.index("-i") + 1])
        dst = Path(cmd[-1])
        dst.write_bytes(src.read_bytes())

        class Result:
            returncode = 0
            stderr = ""

        return Result()

    monkeypatch.setattr(prep_mod.subprocess, "run", fake_run)

    kept, skipped = prep_mod.prepare_dataset(
        raw_dir=raw_dir,
        metadata_csv=meta,
        output_dir=out_dir,
        sample_rate=22050,
    )
    assert kept == 1
    assert skipped == 4
    assert (out_dir / "wavs" / "utt1.wav").is_file()
    assert not (out_dir / "wavs" / "short.wav").is_file()
    out_csv = (out_dir / "metadata.csv").read_text(encoding="utf-8").strip()
    assert out_csv == "utt1|Normalized text."
