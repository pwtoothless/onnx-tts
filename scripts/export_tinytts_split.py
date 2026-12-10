#!/usr/bin/env python3
"""Export a trained Tiny-TTS (SynthesizerTrn) PyTorch checkpoint to 4 split ONNX files.

Produces:
  - text_encoder.onnx
  - duration_predictor.onnx
  - flow.onnx
  - decoder.onnx
  - tinytts.json

Run this script inside your training environment where PyTorch and the Tiny-TTS
repository (`tronghieuit/tiny-tts`) are installed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def export_tinytts_split(
    *,
    checkpoint: Path,
    tinytts_repo: Path,
    output_dir: Path,
    opset: int = 14,
    sample_rate: int = 44100,
) -> None:
    import torch

    repo_str = str(tinytts_repo.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    from tiny_tts.infer import load_engine  # type: ignore[import-not-found]
    from tiny_tts.utils.config import SPK2ID  # type: ignore[import-not-found]

    model = load_engine(str(checkpoint), device="cpu")
    model.eval()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Dummy shapes for tracing
    seq_len = 12
    x = torch.randint(0, 50, (1, seq_len), dtype=torch.long)
    x_len = torch.LongTensor([seq_len])
    tone = torch.zeros((1, seq_len), dtype=torch.long)
    lang = torch.full((1, seq_len), 2, dtype=torch.long)
    bert = torch.zeros((1, 1024, seq_len), dtype=torch.float32)
    ja_bert = torch.zeros((1, 768, seq_len), dtype=torch.float32)
    default_sid = next(iter(SPK2ID.values())) if SPK2ID else 0
    sid = torch.LongTensor([default_sid])

    has_spk_emb = getattr(model, "emb_g", None) is not None

    class TextEncoderWrapper(torch.nn.Module):
        def __init__(self, m: torch.nn.Module) -> None:
            super().__init__()
            self.m = m

        def forward(self, phone_ids, phone_lengths, tone_ids, language_ids, bert, ja_bert, speaker_id):
            if has_spk_emb:
                g = self.m.emb_g(speaker_id).unsqueeze(-1)
                x_enc, m_p, logs_p, x_mask = self.m.enc_p(
                    phone_ids, phone_lengths, tone_ids, language_ids, bert, ja_bert, g=g
                )
                return x_enc, m_p, logs_p, x_mask, g
            x_enc, m_p, logs_p, x_mask = self.m.enc_p(
                phone_ids, phone_lengths, tone_ids, language_ids, bert, ja_bert
            )
            return x_enc, m_p, logs_p, x_mask

    class DurationPredictorWrapper(torch.nn.Module):
        def __init__(self, m: torch.nn.Module) -> None:
            super().__init__()
            self.m = m

        def forward(self, x, x_mask, g=None):
            if getattr(self.m, "use_sdp", False):
                return self.m.dp(x, x_mask, g=g, reverse=True, noise_scale=0.8)
            return self.m.dp(x, x_mask, g=g)

    class FlowWrapper(torch.nn.Module):
        def __init__(self, m: torch.nn.Module) -> None:
            super().__init__()
            self.m = m

        def forward(self, z_p, y_mask, g=None):
            return self.m.flow(z_p, y_mask, g=g, reverse=True)

    class DecoderWrapper(torch.nn.Module):
        def __init__(self, m: torch.nn.Module) -> None:
            super().__init__()
            self.m = m

        def forward(self, z, g=None):
            return self.m.dec(z, g=g)

    enc_w = TextEncoderWrapper(model).eval()
    dp_w = DurationPredictorWrapper(model).eval()
    flow_w = FlowWrapper(model).eval()
    dec_w = DecoderWrapper(model).eval()

    with torch.no_grad():
        if has_spk_emb:
            x_enc, _, _, x_mask, g = enc_w(x, x_len, tone, lang, bert, ja_bert, sid)
            enc_output_names = ["x_enc", "m_p", "logs_p", "x_mask", "g"]
        else:
            x_enc, _, _, x_mask = enc_w(x, x_len, tone, lang, bert, ja_bert, sid)
            g = None
            enc_output_names = ["x_enc", "m_p", "logs_p", "x_mask"]

        inter_channels = x_enc.shape[1]
        y_len = 24
        z_p = torch.zeros((1, inter_channels, y_len), dtype=torch.float32)
        y_mask = torch.ones((1, 1, y_len), dtype=torch.float32)

        torch.onnx.export(
            enc_w,
            (x, x_len, tone, lang, bert, ja_bert, sid),
            str(output_dir / "text_encoder.onnx"),
            opset_version=opset,
            do_constant_folding=True,
            input_names=["phone_ids", "phone_lengths", "tone_ids", "language_ids", "bert", "ja_bert", "speaker_id"],
            output_names=enc_output_names,
            dynamic_axes={
                "phone_ids": {0: "batch", 1: "seq"},
                "phone_lengths": {0: "batch"},
                "tone_ids": {0: "batch", 1: "seq"},
                "language_ids": {0: "batch", 1: "seq"},
                "bert": {0: "batch", 2: "seq"},
                "ja_bert": {0: "batch", 2: "seq"},
                "speaker_id": {0: "batch"},
                "x_enc": {0: "batch", 2: "seq"},
                "m_p": {0: "batch", 2: "seq"},
                "logs_p": {0: "batch", 2: "seq"},
                "x_mask": {0: "batch", 2: "seq"},
            },
        )

        dp_inputs = (x_enc, x_mask, g) if g is not None else (x_enc, x_mask)
        dp_in_names = ["x", "x_mask", "g"] if g is not None else ["x", "x_mask"]
        torch.onnx.export(
            dp_w,
            dp_inputs,
            str(output_dir / "duration_predictor.onnx"),
            opset_version=opset,
            do_constant_folding=True,
            input_names=dp_in_names,
            output_names=["logw"],
            dynamic_axes={
                "x": {0: "batch", 2: "seq"},
                "x_mask": {0: "batch", 2: "seq"},
                "logw": {0: "batch", 2: "seq"},
            },
        )

        flow_inputs = (z_p, y_mask, g) if g is not None else (z_p, y_mask)
        flow_in_names = ["z_p", "y_mask", "g"] if g is not None else ["z_p", "y_mask"]
        torch.onnx.export(
            flow_w,
            flow_inputs,
            str(output_dir / "flow.onnx"),
            opset_version=opset,
            do_constant_folding=True,
            input_names=flow_in_names,
            output_names=["z"],
            dynamic_axes={
                "z_p": {0: "batch", 2: "frames"},
                "y_mask": {0: "batch", 2: "frames"},
                "z": {0: "batch", 2: "frames"},
            },
        )

        dec_inputs = (z_p, g) if g is not None else (z_p,)
        dec_in_names = ["z", "g"] if g is not None else ["z"]
        torch.onnx.export(
            dec_w,
            dec_inputs,
            str(output_dir / "decoder.onnx"),
            opset_version=opset,
            do_constant_folding=True,
            input_names=dec_in_names,
            output_names=["audio"],
            dynamic_axes={
                "z": {0: "batch", 2: "frames"},
                "audio": {0: "batch", 2: "samples"},
            },
        )

    meta = {
        "sample_rate": sample_rate,
        "language": "EN",
        "add_blank": True,
        "speaker_id_map": {str(k): int(v) for k, v in SPK2ID.items()} if SPK2ID else {"default": 0},
        "description": f"Tiny-TTS 4-file split exported from {checkpoint.name}",
    }
    (output_dir / "tinytts.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Exported Tiny-TTS 4-file split ONNX bundle to: {output_dir}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export a Tiny-TTS PyTorch checkpoint to 4 split ONNX files."
    )
    parser.add_argument("--checkpoint", required=True, type=Path, help="Path to G_*.pth checkpoint")
    parser.add_argument("--tinytts-repo", required=True, type=Path, help="Path to cloned tronghieuit/tiny-tts repo")
    parser.add_argument("--output-dir", required=True, type=Path, help="Target voice directory")
    parser.add_argument("--opset", type=int, default=14, help="ONNX opset version (default: 14)")
    parser.add_argument("--sample-rate", type=int, default=44100, help="Audio sample rate (default: 44100)")
    args = parser.parse_args(argv)

    export_tinytts_split(
        checkpoint=args.checkpoint,
        tinytts_repo=args.tinytts_repo,
        output_dir=args.output_dir,
        opset=args.opset,
        sample_rate=args.sample_rate,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
