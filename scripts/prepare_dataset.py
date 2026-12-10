#!/usr/bin/env python3
"""Prepare and validate an audio + metadata.csv dataset for Piper or Tiny-TTS training."""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path


def _check_ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            "ffmpeg is required to resample/trim audio. Install it with: sudo apt install ffmpeg"
        )
    return ffmpeg


def _resolve_audio_path(raw_wavs_dir: Path, utt_id: str) -> Path | None:
    stem = Path(utt_id).stem if "." in utt_id else utt_id
    for ext in (".wav", ".flac", ".mp3", ".ogg", ".m4a"):
        candidate = raw_wavs_dir / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
    direct = raw_wavs_dir / utt_id
    if direct.is_file():
        return direct
    return None


def prepare_dataset(
    *,
    raw_dir: Path,
    metadata_csv: Path,
    output_dir: Path,
    sample_rate: int = 22050,
    trim_silence: bool = True,
    min_duration: float = 0.5,
    max_duration: float = 15.0,
) -> tuple[int, int]:
    """Normalize audio clips via ffmpeg and write clean LJSpeech-style metadata.csv."""
    ffmpeg = _check_ffmpeg()
    wavs_out = output_dir / "wavs"
    wavs_out.mkdir(parents=True, exist_ok=True)

    kept_rows: list[tuple[str, str]] = []
    skipped = 0

    with metadata_csv.open("r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="|")
        for row_num, row in enumerate(reader, start=1):
            if not row or not row[0].strip():
                continue
            if len(row) < 2:
                print(f"[WARN] Line {row_num}: expected 'id|text', got {row}", file=sys.stderr)
                skipped += 1
                continue

            utt_id = Path(row[0].strip()).stem
            # LJSpeech has 2 or 3 columns (id|raw|normalized); prefer normalized if present
            transcript = (row[2] if len(row) >= 3 and row[2].strip() else row[1]).strip()
            if not transcript:
                print(f"[WARN] Line {row_num} ({utt_id}): empty transcript", file=sys.stderr)
                skipped += 1
                continue

            src_audio = _resolve_audio_path(raw_dir, row[0].strip())
            if src_audio is None:
                print(f"[WARN] Line {row_num}: audio not found for {row[0]!r}", file=sys.stderr)
                skipped += 1
                continue

            dst_wav = wavs_out / f"{utt_id}.wav"
            filters = []
            if trim_silence:
                filters.append(
                    "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.1:"
                    "stop_periods=-1:stop_duration=0.25:stop_threshold=-45dB"
                )
            cmd = [
                ffmpeg,
                "-y",
                "-v",
                "error",
                "-i",
                str(src_audio),
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                "-sample_fmt",
                "s16",
            ]
            if filters:
                cmd.extend(["-af", ",".join(filters)])
            cmd.append(str(dst_wav))

            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0 or not dst_wav.is_file():
                print(
                    f"[WARN] Line {row_num} ({utt_id}): ffmpeg failed: {proc.stderr.strip()}",
                    file=sys.stderr,
                )
                skipped += 1
                continue

            # Validate WAV duration using stdlib wave
            import wave

            with wave.open(str(dst_wav), "rb") as wf:
                dur = wf.getnframes() / float(wf.getframerate() or sample_rate)
            if dur < min_duration or dur > max_duration:
                print(
                    f"[WARN] Line {row_num} ({utt_id}): duration {dur:.2f}s outside "
                    f"[{min_duration}, {max_duration}]s; skipping",
                    file=sys.stderr,
                )
                dst_wav.unlink(missing_ok=True)
                skipped += 1
                continue

            kept_rows.append((utt_id, transcript))

    out_csv = output_dir / "metadata.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="|", quoting=csv.QUOTE_MINIMAL)
        for utt_id, transcript in kept_rows:
            writer.writerow([utt_id, transcript])

    print(
        f"Dataset prepared in {output_dir}: {len(kept_rows)} clips kept, {skipped} skipped "
        f"({sample_rate} Hz mono 16-bit PCM)."
    )
    return len(kept_rows), skipped


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Resample audio clips and validate metadata.csv for Piper / Tiny-TTS training."
    )
    parser.add_argument("--raw-dir", required=True, type=Path, help="Directory of raw audio clips")
    parser.add_argument("--metadata", required=True, type=Path, help="Input pipe-delimited metadata.csv")
    parser.add_argument("--output-dir", required=True, type=Path, help="Output prepared dataset directory")
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=22050,
        help="Target sample rate (22050 for Piper, 44100 for Tiny-TTS; default: 22050)",
    )
    parser.add_argument("--no-trim", action="store_true", help="Disable ffmpeg silence trimming")
    parser.add_argument("--min-duration", type=float, default=0.5, help="Minimum clip duration in seconds")
    parser.add_argument("--max-duration", type=float, default=15.0, help="Maximum clip duration in seconds")
    args = parser.parse_args(argv)

    prepare_dataset(
        raw_dir=args.raw_dir,
        metadata_csv=args.metadata,
        output_dir=args.output_dir,
        sample_rate=args.sample_rate,
        trim_silence=not args.no_trim,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
