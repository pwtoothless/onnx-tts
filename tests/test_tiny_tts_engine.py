"""Tests for TinyTtsSplitEngine symbol mapping, G2P, and 4-stage ONNX execution."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from onnx_tts.engines.tiny_tts import (
    DEFAULT_TINYTTS_SYMBOLS,
    LANGUAGE_ID_MAP,
    LANGUAGE_TONE_START_MAP,
    TinyTtsSplitEngine,
    _normalize_english_text,
)
from tests.conftest import create_toy_tiny_tts_dir, make_settings


def test_tiny_tts_symbol_table_constants() -> None:
    assert DEFAULT_TINYTTS_SYMBOLS[0] == "_"
    assert "V" in DEFAULT_TINYTTS_SYMBOLS
    assert "UNK" in DEFAULT_TINYTTS_SYMBOLS
    assert LANGUAGE_ID_MAP["EN"] == 2
    assert LANGUAGE_TONE_START_MAP["EN"] == 7


def test_tiny_tts_text_to_ids_and_4stage_synthesis(tmp_path: Path) -> None:
    model_dir = create_toy_tiny_tts_dir(tmp_path, "tiny_test", sample_rate=44100)
    engine = TinyTtsSplitEngine(model_dir, make_settings([tmp_path]))

    phone_ids, tone_ids, lang_ids = engine.text_to_ids("Hello world 23! Zqxjkl")
    assert len(phone_ids) == len(tone_ids) == len(lang_ids)
    # add_blank=True produces odd length 2*N + 1 with 0 blanks at even indices
    assert len(phone_ids) % 2 == 1
    assert all(phone_ids[i] == 0 for i in range(0, len(phone_ids), 2))
    assert any(t >= LANGUAGE_TONE_START_MAP["EN"] for t in tone_ids[1::2])
    assert all(l == LANGUAGE_ID_MAP["EN"] for l in lang_ids[1::2])

    res = engine.synthesize("Testing 1 2 3!", speaker="female", length_scale=1.2)
    assert res.sample_rate == 44100
    assert res.sample_width == 2
    assert res.channels == 1
    assert res.num_frames > 0
    assert res.to_wav_bytes()[:4] == b"RIFF"


def test_tiny_tts_empty_and_custom_override(tmp_path: Path) -> None:
    model_dir = create_toy_tiny_tts_dir(tmp_path, "tiny_custom", write_override=False)
    (model_dir / "tinytts.json").write_text(
        json.dumps(
            {
                "sample_rate": 22050,
                "add_blank": False,
                "speakers": ["narrator"],
                "description": "Custom override voice",
            }
        ),
        encoding="utf-8",
    )
    engine = TinyTtsSplitEngine(model_dir, make_settings([tmp_path]))
    assert engine.metadata.sample_rate == 22050
    assert engine.metadata.speakers == {"narrator": 0}
    assert engine.synthesize("   ").pcm_bytes == b""

    res = engine.synthesize("Hello there.")
    assert res.sample_rate == 22050
    assert res.num_frames > 0

    engine.close()
    with pytest.raises(RuntimeError, match="closed"):
        engine.synthesize("Hello there.")


def test_tiny_tts_thousands_normalization_and_scalar_noise_w(tmp_path: Path) -> None:
    assert _normalize_english_text("There are 1,250 items and 3.50 dollars.") == (
        "There are one thousand two hundred fifty items and three point five zero dollars."
    )

    model_dir = create_toy_tiny_tts_dir(tmp_path, "tiny_scalar_dp")
    # Replace duration_predictor.onnx with one taking scalar noise_scale_w (rank 0) and no g
    dp_inputs = [
        helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, "T"]),
        helper.make_tensor_value_info("x_mask", TensorProto.FLOAT, [1, 1, "T"]),
        helper.make_tensor_value_info("noise_scale_w", TensorProto.FLOAT, []),
    ]
    dp_outputs = [helper.make_tensor_value_info("logw", TensorProto.FLOAT, [1, 1, "T"])]
    dp_zero = numpy_helper.from_array(np.array([0.0], dtype=np.float32), name="dp_zero")
    dp_nodes = [
        helper.make_node("Mul", ["x_mask", "dp_zero"], ["z"]),
        helper.make_node("Add", ["z", "noise_scale_w"], ["logw"]),
    ]
    dp_graph = helper.make_graph(dp_nodes, "dp_scalar", dp_inputs, dp_outputs, initializer=[dp_zero])
    dp_model = helper.make_model(dp_graph, opset_imports=[helper.make_opsetid("", 14)])
    dp_model.ir_version = 8
    onnx.save(dp_model, str(model_dir / "duration_predictor.onnx"))

    engine = TinyTtsSplitEngine(model_dir, make_settings([tmp_path]))
    res = engine.synthesize("1,000 tests", noise_w=0.5)
    assert res.num_frames > 0
