"""Tests for INT8 ONNX quantization script (Piper & Tiny-TTS)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from tests.conftest import create_toy_piper_model, create_toy_tiny_tts_dir

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "quantize_onnx.py"
_SPEC = importlib.util.spec_from_file_location("quantize_onnx", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
quantize_mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(quantize_mod)


def test_quantize_piper_model_and_cli_verify(tmp_path: Path) -> None:
    onnx_path, _ = create_toy_piper_model(tmp_path, "weighted_piper", with_weights=True)
    out_path = tmp_path / "weighted_piper-int8.onnx"

    rc = quantize_mod.main(
        [
            "--input",
            str(onnx_path),
            "--output",
            str(out_path),
            "--weight-type",
            "qint8",
            "--verify",
        ]
    )
    assert rc == 0
    assert out_path.is_file()
    assert Path(f"{out_path}.json").is_file()
    assert out_path.stat().st_size < onnx_path.stat().st_size

    q_model = onnx.load(str(out_path))
    op_types = {node.op_type for node in q_model.graph.node}
    assert any(op in op_types for op in ("DynamicQuantizeLinear", "MatMulInteger"))

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    out = sess.run(
        None,
        {
            "input": np.array([[1, 0, 10, 0, 2]], dtype=np.int64),
            "input_lengths": np.array([5], dtype=np.int64),
            "scales": np.array([0.667, 1.0, 0.8], dtype=np.float32),
        },
    )[0]
    assert out.size > 0


def test_quantize_tiny_tts_directory(tmp_path: Path) -> None:
    src_dir = create_toy_tiny_tts_dir(tmp_path, "tiny_src")
    out_dir = tmp_path / "tiny_src-int8"

    rc = quantize_mod.main(
        [
            "--input",
            str(src_dir),
            "--output",
            str(out_dir),
            "--mode",
            "tiny_tts",
            "--verify",
        ]
    )
    assert rc == 0
    for fname in ("text_encoder.onnx", "duration_predictor.onnx", "flow.onnx", "decoder.onnx", "tinytts.json"):
        assert (out_dir / fname).is_file()


def test_quantize_rejects_same_input_and_output_path(tmp_path: Path) -> None:
    import pytest

    onnx_path, _ = create_toy_piper_model(tmp_path, "same_piper", with_weights=True)
    with pytest.raises(ValueError, match="differ"):
        quantize_mod.quantize_piper_model(onnx_path, onnx_path)

    tiny_dir = create_toy_tiny_tts_dir(tmp_path, "same_tiny")
    with pytest.raises(ValueError, match="differ"):
        quantize_mod.quantize_tiny_tts_dir(tiny_dir, tiny_dir)
