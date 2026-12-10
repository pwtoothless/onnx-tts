"""Shared pytest fixtures and synthetic ONNX model builders."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from onnx_tts.config import Settings


def make_settings(voices_dirs: list[Path], default_voice: str | None = None) -> Settings:
    return Settings(
        voices_dirs=voices_dirs,
        default_voice=default_voice,
        ort_intra_op_threads=1,
        ort_inter_op_threads=1,
        ort_execution_mode="sequential",
    )


def create_toy_piper_model(
    target_dir: Path,
    name: str = "toy_piper",
    *,
    sample_rate: int = 16000,
    phoneme_type: str = "text",
    multi_speaker: bool = False,
    with_weights: bool = False,
) -> tuple[Path, Path]:
    """Create a valid minimal Piper ONNX graph and .onnx.json sidecar."""
    target_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = target_dir / f"{name}.onnx"
    json_path = Path(f"{onnx_path}.json")

    inputs = [
        helper.make_tensor_value_info("input", TensorProto.INT64, ["batch", "phonemes"]),
        helper.make_tensor_value_info("input_lengths", TensorProto.INT64, ["batch"]),
        helper.make_tensor_value_info("scales", TensorProto.FLOAT, [3]),
    ]
    if multi_speaker:
        inputs.append(helper.make_tensor_value_info("sid", TensorProto.INT64, ["batch"]))

    outputs = [
        helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch", 1, 1, "samples"])
    ]

    # Build graph: Cast(input -> float) -> optionally MatMul -> Scale -> Reshape -> Sin -> clip-friendly wave
    initializers = []
    nodes = [
        helper.make_node("Cast", ["input"], ["x_float"], to=TensorProto.FLOAT),
    ]

    if with_weights:
        # Repeat/expand or MatMul over fixed inner projection so dynamic quantization quantizes MatMul weights
        w_init = numpy_helper.from_array(
            np.random.default_rng(42).normal(0, 0.05, size=(1, 64)).astype(np.float32),
            name="proj_w",
        )
        w2_init = numpy_helper.from_array(
            np.random.default_rng(7).normal(0, 0.05, size=(64, 32)).astype(np.float32),
            name="proj_w2",
        )
        initializers.extend([w_init, w2_init])
        shape_col = numpy_helper.from_array(np.array([-1, 1], dtype=np.int64), name="shape_col")
        shape_4d = numpy_helper.from_array(np.array([1, 1, 1, -1], dtype=np.int64), name="shape_4d")
        initializers.extend([shape_col, shape_4d])
        nodes.extend(
            [
                helper.make_node("Reshape", ["x_float", "shape_col"], ["x_col"]),
                helper.make_node("MatMul", ["x_col", "proj_w"], ["h1"]),
                helper.make_node("MatMul", ["h1", "proj_w2"], ["h2"]),
                helper.make_node("Sin", ["h2"], ["wave"]),
                helper.make_node("Reshape", ["wave", "shape_4d"], ["output"]),
            ]
        )
    else:
        scale_const = numpy_helper.from_array(np.array([0.05], dtype=np.float32), name="amp_scale")
        shape_4d = numpy_helper.from_array(np.array([1, 1, 1, -1], dtype=np.int64), name="shape_4d")
        initializers.extend([scale_const, shape_4d])
        nodes.extend(
            [
                helper.make_node("Mul", ["x_float", "amp_scale"], ["scaled"]),
                helper.make_node("Sin", ["scaled"], ["wave"]),
                helper.make_node("Reshape", ["wave", "shape_4d"], ["output"]),
            ]
        )
        if multi_speaker:
            sid_scale = numpy_helper.from_array(np.array([0.01], dtype=np.float32), name="sid_scale")
            initializers.append(sid_scale)
            nodes = [
                helper.make_node("Cast", ["input"], ["x_float"], to=TensorProto.FLOAT),
                helper.make_node("Cast", ["sid"], ["sid_float"], to=TensorProto.FLOAT),
                helper.make_node("Mul", ["sid_float", "sid_scale"], ["sid_off"]),
                helper.make_node("Mul", ["x_float", "amp_scale"], ["scaled"]),
                helper.make_node("Add", ["scaled", "sid_off"], ["shifted"]),
                helper.make_node("Sin", ["shifted"], ["wave"]),
                helper.make_node("Reshape", ["wave", "shape_4d"], ["output"]),
            ]

    graph = helper.make_graph(nodes, f"{name}_graph", inputs, outputs, initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
    model.ir_version = 8
    onnx.save(model, str(onnx_path))

    phoneme_id_map = {
        "_": [0],
        "^": [1],
        "$": [2],
        " ": [3],
        ".": [4],
        ",": [5],
        "!": [6],
        "?": [7],
    }
    for idx, ch in enumerate("abcdefghijklmnopqrstuvwxyz", start=10):
        phoneme_id_map[ch] = [idx]

    cfg = {
        "audio": {"sample_rate": sample_rate, "quality": "test"},
        "espeak": {"voice": "en-us"},
        "inference": {"noise_scale": 0.667, "length_scale": 1.0, "noise_w": 0.8},
        "phoneme_type": phoneme_type,
        "phoneme_map": {},
        "phoneme_id_map": phoneme_id_map,
        "num_speakers": 2 if multi_speaker else 1,
        "speaker_id_map": {"alice": 0, "bob": 1} if multi_speaker else {},
        "language": {"code": "en_US"},
        "dataset": name,
    }
    json_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return onnx_path, json_path


def create_toy_tiny_tts_dir(
    parent_dir: Path,
    name: str = "toy_tiny",
    *,
    sample_rate: int = 44100,
    inter_channels: int = 4,
    gin_channels: int = 8,
    write_override: bool = True,
) -> Path:
    """Create a valid 4-file split Tiny-TTS ONNX directory."""
    model_dir = parent_dir / name
    model_dir.mkdir(parents=True, exist_ok=True)

    # 1. text_encoder.onnx
    # Inputs: phone_ids [1, T], phone_lengths [1], tone_ids [1, T], language_ids [1, T],
    #         bert [1, 1024, T], ja_bert [1, 768, T], speaker_id [1]
    # Outputs: x_enc [1, C, T], m_p [1, C, T], logs_p [1, C, T], x_mask [1, 1, T], g [1, G, 1]
    enc_inputs = [
        helper.make_tensor_value_info("phone_ids", TensorProto.INT64, [1, "T"]),
        helper.make_tensor_value_info("phone_lengths", TensorProto.INT64, [1]),
        helper.make_tensor_value_info("tone_ids", TensorProto.INT64, [1, "T"]),
        helper.make_tensor_value_info("language_ids", TensorProto.INT64, [1, "T"]),
        helper.make_tensor_value_info("bert", TensorProto.FLOAT, [1, 1024, "T"]),
        helper.make_tensor_value_info("ja_bert", TensorProto.FLOAT, [1, 768, "T"]),
        helper.make_tensor_value_info("speaker_id", TensorProto.INT64, [1]),
    ]
    enc_outputs = [
        helper.make_tensor_value_info("x_enc", TensorProto.FLOAT, [1, inter_channels, "T"]),
        helper.make_tensor_value_info("m_p", TensorProto.FLOAT, [1, inter_channels, "T"]),
        helper.make_tensor_value_info("logs_p", TensorProto.FLOAT, [1, inter_channels, "T"]),
        helper.make_tensor_value_info("x_mask", TensorProto.FLOAT, [1, 1, "T"]),
        helper.make_tensor_value_info("g", TensorProto.FLOAT, [1, gin_channels, 1]),
    ]
    w_emb = numpy_helper.from_array(
        np.ones((256, inter_channels), dtype=np.float32) * 0.01, name="w_emb"
    )
    w_spk = numpy_helper.from_array(
        np.ones((4, gin_channels), dtype=np.float32) * 0.1, name="w_spk"
    )
    shape_g = numpy_helper.from_array(np.array([1, gin_channels, 1], dtype=np.int64), name="shape_g")
    perm_021 = [0, 2, 1]
    zero_const = numpy_helper.from_array(np.array([0.0], dtype=np.float32), name="zero_c")
    one_const = numpy_helper.from_array(np.array([1.0], dtype=np.float32), name="one_c")
    neg_two = numpy_helper.from_array(np.array([-2.0], dtype=np.float32), name="neg_two")
    slice_axes = numpy_helper.from_array(np.array([1], dtype=np.int64), name="slice_axes")
    slice_starts = numpy_helper.from_array(np.array([0], dtype=np.int64), name="slice_starts")
    slice_ends = numpy_helper.from_array(np.array([1], dtype=np.int64), name="slice_ends")
    enc_nodes = [
        helper.make_node("Gather", ["w_emb", "phone_ids"], ["emb_t"], axis=0),  # [1, T, C]
        helper.make_node("Transpose", ["emb_t"], ["x_enc"], perm=perm_021),    # [1, C, T]
        helper.make_node("Mul", ["x_enc", "one_c"], ["m_p"]),
        helper.make_node("Mul", ["x_enc", "zero_c"], ["zeros_ct"]),
        helper.make_node("Add", ["zeros_ct", "neg_two"], ["logs_p"]),
        helper.make_node("Slice", ["x_enc", "slice_starts", "slice_ends", "slice_axes"], ["first_ch"]),
        helper.make_node("Mul", ["first_ch", "zero_c"], ["z_mask"]),
        helper.make_node("Add", ["z_mask", "one_const"], ["x_mask"]),
        helper.make_node("Gather", ["w_spk", "speaker_id"], ["spk_vec"], axis=0),
        helper.make_node("Reshape", ["spk_vec", "shape_g"], ["g"]),
    ]
    # Fix node input name one_const vs one_c
    enc_nodes[7] = helper.make_node("Add", ["z_mask", "one_c"], ["x_mask"])
    enc_graph = helper.make_graph(
        enc_nodes,
        "text_encoder",
        enc_inputs,
        enc_outputs,
        initializer=[w_emb, w_spk, shape_g, zero_const, one_const, neg_two, slice_axes, slice_starts, slice_ends],
    )
    enc_model = helper.make_model(enc_graph, opset_imports=[helper.make_opsetid("", 14)])
    enc_model.ir_version = 8
    onnx.save(enc_model, str(model_dir / "text_encoder.onnx"))

    # 2. duration_predictor.onnx: inputs (x, x_mask, g) -> logw [1, 1, T]
    dp_inputs = [
        helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, inter_channels, "T"]),
        helper.make_tensor_value_info("x_mask", TensorProto.FLOAT, [1, 1, "T"]),
        helper.make_tensor_value_info("g", TensorProto.FLOAT, [1, gin_channels, 1]),
    ]
    dp_outputs = [
        helper.make_tensor_value_info("logw", TensorProto.FLOAT, [1, 1, "T"]),
    ]
    log_dur = numpy_helper.from_array(np.array([0.7], dtype=np.float32), name="log_dur")  # exp(0.7) ~ 2 frames/phone
    dp_zero = numpy_helper.from_array(np.array([0.0], dtype=np.float32), name="dp_zero")
    dp_nodes = [
        helper.make_node("Mul", ["x_mask", "dp_zero"], ["z"]),
        helper.make_node("Add", ["z", "log_dur"], ["logw"]),
    ]
    dp_graph = helper.make_graph(dp_nodes, "duration_predictor", dp_inputs, dp_outputs, initializer=[log_dur, dp_zero])
    dp_model = helper.make_model(dp_graph, opset_imports=[helper.make_opsetid("", 14)])
    dp_model.ir_version = 8
    onnx.save(dp_model, str(model_dir / "duration_predictor.onnx"))

    # 3. flow.onnx: inputs (z_p, y_mask, g) -> z [1, C, T_y]
    flow_inputs = [
        helper.make_tensor_value_info("z_p", TensorProto.FLOAT, [1, inter_channels, "T_y"]),
        helper.make_tensor_value_info("y_mask", TensorProto.FLOAT, [1, 1, "T_y"]),
        helper.make_tensor_value_info("g", TensorProto.FLOAT, [1, gin_channels, 1]),
    ]
    flow_outputs = [
        helper.make_tensor_value_info("z", TensorProto.FLOAT, [1, inter_channels, "T_y"]),
    ]
    w_flow = numpy_helper.from_array(
        np.eye(inter_channels, dtype=np.float32), name="w_flow"
    )
    flow_nodes = [
        helper.make_node("Transpose", ["z_p"], ["z_t"], perm=[0, 2, 1]),
        helper.make_node("MatMul", ["z_t", "w_flow"], ["z_proj"]),
        helper.make_node("Transpose", ["z_proj"], ["z_out"], perm=[0, 2, 1]),
        helper.make_node("Mul", ["z_out", "y_mask"], ["z"]),
    ]
    flow_graph = helper.make_graph(flow_nodes, "flow", flow_inputs, flow_outputs, initializer=[w_flow])
    flow_model = helper.make_model(flow_graph, opset_imports=[helper.make_opsetid("", 14)])
    flow_model.ir_version = 8
    onnx.save(flow_model, str(model_dir / "flow.onnx"))

    # 4. decoder.onnx: inputs (z [1, C, T_y], g [1, G, 1]) -> audio [1, 1, samples]
    # Upsample by 64x using ConvTranspose or Tile/Reshape so audio has realistic frames
    dec_inputs = [
        helper.make_tensor_value_info("z", TensorProto.FLOAT, [1, inter_channels, "T_y"]),
        helper.make_tensor_value_info("g", TensorProto.FLOAT, [1, gin_channels, 1]),
    ]
    dec_outputs = [
        helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, 1, "samples"]),
    ]
    # Project C -> 64 channels via MatMul, then reshape [1, T_y, 64] -> [1, 1, T_y*64] -> Sin -> *0.25
    w_dec = numpy_helper.from_array(
        np.ones((inter_channels, 64), dtype=np.float32) * 0.25, name="w_dec"
    )
    dec_shape = numpy_helper.from_array(np.array([1, 1, -1], dtype=np.int64), name="dec_shape")
    dec_amp = numpy_helper.from_array(np.array([0.25], dtype=np.float32), name="dec_amp")
    dec_nodes = [
        helper.make_node("Transpose", ["z"], ["z_t"], perm=[0, 2, 1]),      # [1, T_y, C]
        helper.make_node("MatMul", ["z_t", "w_dec"], ["up"]),                # [1, T_y, 64]
        helper.make_node("Reshape", ["up", "dec_shape"], ["flat"]),          # [1, 1, T_y*64]
        helper.make_node("Sin", ["flat"], ["wave"]),
        helper.make_node("Mul", ["wave", "dec_amp"], ["audio"]),
    ]
    dec_graph = helper.make_graph(dec_nodes, "decoder", dec_inputs, dec_outputs, initializer=[w_dec, dec_shape, dec_amp])
    dec_model = helper.make_model(dec_graph, opset_imports=[helper.make_opsetid("", 14)])
    dec_model.ir_version = 8
    onnx.save(dec_model, str(model_dir / "decoder.onnx"))

    if write_override:
        (model_dir / "tinytts.json").write_text(
            json.dumps(
                {
                    "sample_rate": sample_rate,
                    "language": "EN",
                    "speaker_id_map": {"male": 0, "female": 1},
                    "description": f"Synthetic Tiny-TTS ({name})",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return model_dir
