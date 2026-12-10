"""Base interfaces, dataclasses, and ONNX Runtime helpers for TTS engines."""

from __future__ import annotations

import io
import wave
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import onnxruntime as ort

from onnx_tts.config import Settings


@dataclass(slots=True)
class VoiceMetadata:
    """Metadata describing a discovered TTS voice."""

    id: str
    engine: Literal["piper", "tiny_tts"]
    path: Path
    language: str
    sample_rate: int
    speakers: dict[str, int] = field(default_factory=dict)
    num_speakers: int = 1
    quantized: bool = False
    description: str = ""


@dataclass(slots=True)
class SynthesisResult:
    """Synthesized raw 16-bit PCM audio."""

    pcm_bytes: bytes
    sample_rate: int
    sample_width: int = 2
    channels: int = 1

    @property
    def num_frames(self) -> int:
        frame_bytes = self.sample_width * self.channels
        return len(self.pcm_bytes) // frame_bytes if frame_bytes > 0 else 0

    @property
    def duration_seconds(self) -> float:
        return self.num_frames / self.sample_rate if self.sample_rate > 0 else 0.0

    def to_wav_bytes(self) -> bytes:
        """Wrap raw PCM bytes in a standard RIFF WAV container."""
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(self.channels)
            wf.setsampwidth(self.sample_width)
            wf.setframerate(self.sample_rate)
            wf.writeframes(self.pcm_bytes)
        return buf.getvalue()


def build_session_options(settings: Settings) -> ort.SessionOptions:
    """Build CPU-optimized ONNX Runtime SessionOptions."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.enable_cpu_mem_arena = True
    opts.enable_mem_pattern = True
    opts.intra_op_num_threads = settings.ort_intra_op_threads
    opts.inter_op_num_threads = settings.ort_inter_op_threads
    if settings.ort_execution_mode == "parallel":
        opts.execution_mode = ort.ExecutionMode.ORT_PARALLEL
    else:
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return opts


def create_cpu_session(model_path: Path, settings: Settings) -> ort.InferenceSession:
    """Create an ONNX Runtime InferenceSession forced onto CPUExecutionProvider."""
    opts = build_session_options(settings)
    return ort.InferenceSession(
        str(model_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


def float32_to_pcm16(audio: np.ndarray) -> bytes:
    """Convert float32 waveform array to little-endian 16-bit signed PCM bytes."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return b""
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    max_abs = float(np.max(np.abs(arr)))
    if max_abs > 1.0:
        arr = arr / max_abs
    pcm = np.clip(arr * 32767.0, -32768.0, 32767.0).astype("<i2")
    return pcm.tobytes()


def detect_quantized_name_or_model(path: Path) -> bool:
    """Detect if an ONNX model appears INT8/UINT8 quantized by name or suffix."""
    lower = path.name.lower()
    if any(tag in lower for tag in ("int8", "uint8", "quant", "q8")):
        return True
    if path.is_dir():
        return any(
            any(tag in child.name.lower() for tag in ("int8", "uint8", "quant", "q8"))
            for child in path.glob("*.onnx")
        )
    return False


class TtsEngine(ABC):
    """Abstract base class for all ONNX TTS inference engines."""

    metadata: VoiceMetadata

    @abstractmethod
    def synthesize(
        self,
        text: str,
        speaker: str | int | None = None,
        length_scale: float | None = None,
        noise_scale: float | None = None,
        noise_w: float | None = None,
    ) -> SynthesisResult:
        """Synthesize input text into 16-bit PCM audio."""

    def close(self) -> None:
        """Release underlying ONNX Runtime resources if needed."""
        return None
