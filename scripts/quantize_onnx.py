#!/usr/bin/env python3
"""Quantize Piper or Tiny-TTS ONNX voice models to INT8 to reduce storage and CPU memory."""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic

TINY_TTS_FILES = (
    "text_encoder.onnx",
    "duration_predictor.onnx",
    "flow.onnx",
    "decoder.onnx",
)

logger = logging.getLogger("quantize_onnx")


def _weight_type_from_str(name: str) -> QuantType:
    cleaned = name.strip().lower()
    if cleaned == "qint8":
        return QuantType.QInt8
    if cleaned == "quint8":
        return QuantType.QUInt8
    raise ValueError(f"Unsupported weight_type {name!r}; expected 'qint8' or 'quint8'.")


def _is_tiny_tts_dir(path: Path) -> bool:
    return path.is_dir() and all((path / f).is_file() for f in TINY_TTS_FILES)


def quantize_piper_model(
    input_onnx: Path,
    output_onnx: Path | None = None,
    *,
    weight_type: str = "qint8",
    per_channel: bool = False,
) -> tuple[Path, Path | None]:
    """Quantize a single Piper .onnx model and copy its .onnx.json sidecar."""
    input_onnx = Path(input_onnx)
    if not input_onnx.is_file():
        raise FileNotFoundError(f"Input ONNX model not found: {input_onnx}")

    if output_onnx is None:
        output_onnx = input_onnx.with_name(f"{input_onnx.stem}-int8.onnx")
    else:
        output_onnx = Path(output_onnx)
    if input_onnx.resolve() == output_onnx.resolve():
        raise ValueError(f"Output path must differ from input path: {output_onnx}")
    output_onnx.parent.mkdir(parents=True, exist_ok=True)

    q_type = _weight_type_from_str(weight_type)
    quantize_dynamic(
        model_input=str(input_onnx),
        model_output=str(output_onnx),
        per_channel=per_channel,
        weight_type=q_type,
    )

    src_json = Path(f"{input_onnx}.json")
    dst_json: Path | None = None
    if src_json.is_file():
        dst_json = Path(f"{output_onnx}.json")
        shutil.copy2(src_json, dst_json)

    return output_onnx, dst_json


def quantize_tiny_tts_dir(
    input_dir: Path,
    output_dir: Path | None = None,
    *,
    weight_type: str = "qint8",
    per_channel: bool = False,
) -> Path:
    """Quantize all 4 Tiny-TTS split ONNX files in a directory."""
    input_dir = Path(input_dir)
    if not _is_tiny_tts_dir(input_dir):
        raise FileNotFoundError(
            f"{input_dir} does not contain all required Tiny-TTS ONNX files: {TINY_TTS_FILES}"
        )

    if output_dir is None:
        output_dir = input_dir.with_name(f"{input_dir.name}-int8")
    else:
        output_dir = Path(output_dir)
    if input_dir.resolve() == output_dir.resolve():
        raise ValueError(f"Output directory must differ from input directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    q_type = _weight_type_from_str(weight_type)
    for fname in TINY_TTS_FILES:
        quantize_dynamic(
            model_input=str(input_dir / fname),
            model_output=str(output_dir / fname),
            per_channel=per_channel,
            weight_type=q_type,
        )

    override_src = input_dir / "tinytts.json"
    if override_src.is_file():
        shutil.copy2(override_src, output_dir / "tinytts.json")

    return output_dir


def _verify_piper(orig_onnx: Path, quant_onnx: Path) -> None:
    def _bench(model_path: Path) -> tuple[float, tuple[int, ...]]:
        sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        input_names = {i.name for i in sess.get_inputs()}
        feed: dict[str, np.ndarray] = {
            "input": np.array([[1, 0, 20, 0, 18, 0, 24, 0, 27, 0, 2]], dtype=np.int64),
            "input_lengths": np.array([11], dtype=np.int64),
            "scales": np.array([0.667, 1.0, 0.8], dtype=np.float32),
        }
        if "sid" in input_names:
            feed["sid"] = np.array([0], dtype=np.int64)
        # Keep only tensors present in model (handles custom toy graphs in tests)
        feed = {k: v for k, v in feed.items() if k in input_names}
        t0 = time.perf_counter()
        out = sess.run(None, feed)[0]
        elapsed = time.perf_counter() - t0
        return elapsed, tuple(np.asarray(out).shape)

    t_orig, shape_orig = _bench(orig_onnx)
    t_quant, shape_quant = _bench(quant_onnx)
    print(
        f"Verify Piper OK: orig={t_orig*1000:.1f}ms shape={shape_orig}, "
        f"quant={t_quant*1000:.1f}ms shape={shape_quant}"
    )


def _verify_tiny_tts(orig_dir: Path, quant_dir: Path) -> None:
    repo_src = Path(__file__).resolve().parents[1] / "src"
    if str(repo_src) not in sys.path:
        sys.path.insert(0, str(repo_src))
    from onnx_tts.config import Settings
    from onnx_tts.engines.tiny_tts import TinyTtsSplitEngine

    settings = Settings.from_env()
    for label, d in (("orig", orig_dir), ("quant", quant_dir)):
        eng = TinyTtsSplitEngine(d, settings)
        t0 = time.perf_counter()
        res = eng.synthesize("Testing quantized Tiny TTS output.")
        dt = (time.perf_counter() - t0) * 1000
        print(
            f"Verify Tiny-TTS ({label}) OK: {dt:.1f}ms, "
            f"{res.num_frames} frames @ {res.sample_rate}Hz"
        )


def _dir_onnx_bytes(directory: Path) -> int:
    return sum((directory / f).stat().st_size for f in TINY_TTS_FILES)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Quantize Piper or Tiny-TTS ONNX models to INT8/UINT8."
    )
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        type=Path,
        help="Path to Piper .onnx file or Tiny-TTS 4-file directory",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Output .onnx path (Piper) or directory (Tiny-TTS)",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "piper", "tiny_tts"],
        default="auto",
        help="Model format (default: auto-detect)",
    )
    parser.add_argument(
        "--weight-type",
        choices=["qint8", "quint8"],
        default="qint8",
        help="Dynamic quantization weight type (default: qint8)",
    )
    parser.add_argument(
        "--per-channel",
        action="store_true",
        help="Enable per-channel weight quantization",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run inference check on original and quantized models",
    )
    args = parser.parse_args(argv)

    mode = args.mode
    if mode == "auto":
        mode = "tiny_tts" if _is_tiny_tts_dir(args.input) else "piper"

    if mode == "piper":
        orig_bytes = args.input.stat().st_size
        out_onnx, out_json = quantize_piper_model(
            args.input,
            args.output,
            weight_type=args.weight_type,
            per_channel=args.per_channel,
        )
        quant_bytes = out_onnx.stat().st_size
        pct = (1.0 - quant_bytes / orig_bytes) * 100 if orig_bytes > 0 else 0.0
        print(
            f"Quantized Piper model: {out_onnx} "
            f"({orig_bytes / 1e6:.2f} MB -> {quant_bytes / 1e6:.2f} MB, {pct:.1f}% smaller)"
        )
        if out_json:
            print(f"Copied sidecar config: {out_json}")
        if args.verify:
            _verify_piper(args.input, out_onnx)
        return 0

    orig_bytes = _dir_onnx_bytes(args.input)
    out_dir = quantize_tiny_tts_dir(
        args.input,
        args.output,
        weight_type=args.weight_type,
        per_channel=args.per_channel,
    )
    quant_bytes = _dir_onnx_bytes(out_dir)
    pct = (1.0 - quant_bytes / orig_bytes) * 100 if orig_bytes > 0 else 0.0
    print(
        f"Quantized Tiny-TTS directory: {out_dir} "
        f"({orig_bytes / 1e6:.2f} MB -> {quant_bytes / 1e6:.2f} MB, {pct:.1f}% smaller)"
    )
    if args.verify:
        _verify_tiny_tts(args.input, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
