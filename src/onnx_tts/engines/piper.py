"""Piper ONNX TTS inference engine."""

from __future__ import annotations

import json
import logging
import re
import threading
from pathlib import Path
from typing import Any

import numpy as np

from onnx_tts.config import Settings

from .base import (
    SynthesisResult,
    TtsEngine,
    VoiceMetadata,
    create_cpu_session,
    detect_quantized_name_or_model,
    float32_to_pcm16,
)
from .phonemizer import EspeakPhonemizer, Phonemizer, TextPhonemizer

logger = logging.getLogger(__name__)

_BOS = "^"
_EOS = "$"
_PAD = "_"
_VOICE_LOCALE_RE = re.compile(r"^([a-z]{2,3})[_-]([A-Za-z]{2})(?:[_-]|$)")
_ESPEAK_LOCALE_RE = re.compile(r"^([a-z]{2,3})-([a-z]{2})(?:-|$)")


def _normalize_piper_language(
    cfg: dict[str, Any], espeak_voice: str, voice_id: str
) -> str:
    """Resolve a clean Home Assistant / BCP-47 style locale code (e.g. en_GB, en_US)."""
    lang_cfg = cfg.get("language", {})
    raw_code = ""
    if isinstance(lang_cfg, dict):
        raw_code = str(lang_cfg.get("code") or "").strip()
    elif lang_cfg:
        raw_code = str(lang_cfg).strip()

    if raw_code:
        return raw_code

    # Infer from voice_id prefix (e.g. en_GB-lessac_rp-low -> en_GB)
    match_id = _VOICE_LOCALE_RE.match(voice_id.strip())
    if match_id:
        return f"{match_id.group(1).lower()}_{match_id.group(2).upper()}"

    # Infer from espeak voice tag (e.g. en-gb-x-rp -> en_GB, en-us -> en_US)
    cleaned_espeak = (espeak_voice or "").strip().lower()
    match_espeak = _ESPEAK_LOCALE_RE.match(cleaned_espeak)
    if match_espeak:
        return f"{match_espeak.group(1)}_{match_espeak.group(2).upper()}"
    if cleaned_espeak:
        return cleaned_espeak.split("-")[0]
    return "en_US"


def build_piper_metadata(
    voice_id: str, onnx_path: Path, cfg: dict[str, Any]
) -> VoiceMetadata:
    """Construct VoiceMetadata from a parsed Piper .onnx.json config."""
    audio_cfg = cfg.get("audio", {})
    sample_rate = int(audio_cfg.get("sample_rate", 22050))
    espeak_voice = str(cfg.get("espeak", {}).get("voice", "en-us"))
    language = _normalize_piper_language(cfg, espeak_voice, voice_id)

    speaker_id_map = {
        str(k): int(v) for k, v in (cfg.get("speaker_id_map") or {}).items()
    }
    num_speakers = int(cfg.get("num_speakers", 1))
    dataset = str(cfg.get("dataset", "")).strip()
    quality = str(audio_cfg.get("quality", "")).strip()
    parts = [p for p in (dataset, quality) if p]
    quantized = detect_quantized_name_or_model(onnx_path)
    if parts:
        label = ", ".join(parts)
        description = f"Piper ONNX ({label}, INT8)" if quantized else f"Piper ONNX ({label})"
    else:
        description = f"Piper ONNX ({voice_id})"

    return VoiceMetadata(
        id=voice_id,
        engine="piper",
        path=onnx_path,
        language=language,
        sample_rate=sample_rate,
        speakers=speaker_id_map,
        num_speakers=num_speakers,
        quantized=quantized,
        description=description,
    )


class PiperOnnxEngine(TtsEngine):
    """Runs standard Piper ``<voice>.onnx`` + ``<voice>.onnx.json`` models on CPU."""

    def __init__(
        self,
        model_path: Path,
        config_path: Path,
        settings: Settings,
        voice_id: str | None = None,
        phonemizer: Phonemizer | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.config_path = Path(config_path)
        self.settings = settings
        self._lock = threading.Lock()

        with self.config_path.open("r", encoding="utf-8") as f:
            self.config: dict[str, Any] = json.load(f)

        vid = voice_id or self.model_path.stem
        self.metadata = build_piper_metadata(vid, self.model_path, self.config)
        self.sample_rate: int = self.metadata.sample_rate
        self.speaker_id_map: dict[str, int] = dict(self.metadata.speakers)
        self.num_speakers: int = self.metadata.num_speakers

        inference_cfg = self.config.get("inference", {})
        self.default_noise_scale: float = float(inference_cfg.get("noise_scale", 0.667))
        self.default_length_scale: float = float(inference_cfg.get("length_scale", 1.0))
        self.default_noise_w: float = float(inference_cfg.get("noise_w", 0.8))

        self.phoneme_type: str = str(self.config.get("phoneme_type", "espeak")).lower()
        self.espeak_voice: str = str(
            self.config.get("espeak", {}).get("voice", "en-us")
        )
        self.phoneme_map: dict[str, list[str] | str] = self.config.get("phoneme_map", {})
        self.phoneme_id_map: dict[str, list[int]] = self.config["phoneme_id_map"]

        if phonemizer is not None:
            self._phonemizer = phonemizer
        elif self.phoneme_type == "text":
            self._phonemizer = TextPhonemizer()
        else:
            self._phonemizer = EspeakPhonemizer(settings.espeak_data_path)

        self._session = create_cpu_session(self.model_path, settings)
        self._input_names = {inp.name for inp in self._session.get_inputs()}

    def phonemes_to_ids(self, phonemes: list[str]) -> list[int]:
        """Convert one sentence of phoneme characters into Piper input IDs."""
        if not phonemes:
            return []

        ids: list[int] = []
        if _BOS in self.phoneme_id_map:
            ids.extend(self.phoneme_id_map[_BOS])
        if _PAD in self.phoneme_id_map:
            ids.extend(self.phoneme_id_map[_PAD])

        pad_ids = self.phoneme_id_map.get(_PAD, [])
        mapped_any = False
        for phoneme in phonemes:
            mapped = self.phoneme_map.get(phoneme)
            tokens = (
                [mapped]
                if isinstance(mapped, str)
                else list(mapped)
                if mapped is not None
                else [phoneme]
            )
            for token in tokens:
                token_ids = self.phoneme_id_map.get(token)
                if token_ids is None:
                    logger.debug("Skipping unmapped phoneme %r for voice %s", token, self.metadata.id)
                    continue
                mapped_any = True
                ids.extend(token_ids)
                ids.extend(pad_ids)

        if not mapped_any:
            return []

        if _EOS in self.phoneme_id_map:
            ids.extend(self.phoneme_id_map[_EOS])
        return ids

    def _resolve_speaker_id(self, speaker: str | int | None) -> int | None:
        if "sid" not in self._input_names and self.num_speakers <= 1:
            return None

        if speaker is None:
            return 0 if ("sid" in self._input_names or self.num_speakers > 1) else None

        if isinstance(speaker, int):
            if speaker < 0 or (self.num_speakers > 0 and speaker >= self.num_speakers):
                raise ValueError(
                    f"Speaker ID {speaker} out of range [0, {self.num_speakers - 1}] "
                    f"for voice {self.metadata.id!r}"
                )
            return speaker

        speaker_str = str(speaker).strip()
        if speaker_str in self.speaker_id_map:
            return self.speaker_id_map[speaker_str]
        if speaker_str.isdigit():
            sid = int(speaker_str)
            if 0 <= sid < max(1, self.num_speakers):
                return sid

        available = sorted(self.speaker_id_map.keys())
        raise ValueError(
            f"Unknown speaker {speaker!r} for voice {self.metadata.id!r}. "
            f"Available speakers: {available}"
        )

    def synthesize(
        self,
        text: str,
        speaker: str | int | None = None,
        length_scale: float | None = None,
        noise_scale: float | None = None,
        noise_w: float | None = None,
    ) -> SynthesisResult:
        cleaned = (text or "").strip()
        if not cleaned:
            return SynthesisResult(pcm_bytes=b"", sample_rate=self.sample_rate)

        sid = self._resolve_speaker_id(speaker)
        n_scale = float(self.default_noise_scale if noise_scale is None else noise_scale)
        l_scale = float(self.default_length_scale if length_scale is None else length_scale)
        n_w = float(self.default_noise_w if noise_w is None else noise_w)

        sentence_phonemes = self._phonemizer.phonemize(cleaned, voice=self.espeak_voice)
        if not sentence_phonemes:
            return SynthesisResult(pcm_bytes=b"", sample_rate=self.sample_rate)

        scales = np.array([n_scale, l_scale, n_w], dtype=np.float32)
        pcm_chunks: list[bytes] = []
        silence_gap = np.zeros(int(self.sample_rate * 0.15), dtype=np.float32)

        with self._lock:
            if self._session is None:
                raise RuntimeError(f"Piper engine for voice {self.metadata.id!r} has been closed.")

            valid_sentences = [
                ids
                for ids in (self.phonemes_to_ids(phonemes) for phonemes in sentence_phonemes)
                if ids
            ]
            for idx, phoneme_ids in enumerate(valid_sentences):
                ort_inputs: dict[str, np.ndarray] = {
                    "input": np.array([phoneme_ids], dtype=np.int64),
                    "input_lengths": np.array([len(phoneme_ids)], dtype=np.int64),
                    "scales": scales,
                }
                if "sid" in self._input_names:
                    ort_inputs["sid"] = np.array([sid or 0], dtype=np.int64)

                outputs = self._session.run(None, ort_inputs)
                audio = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
                pcm_chunks.append(float32_to_pcm16(audio))
                if idx < len(valid_sentences) - 1 and silence_gap.size > 0:
                    pcm_chunks.append(float32_to_pcm16(silence_gap))

        return SynthesisResult(
            pcm_bytes=b"".join(pcm_chunks),
            sample_rate=self.sample_rate,
            sample_width=2,
            channels=1,
        )

    def close(self) -> None:
        with self._lock:
            self._session = None  # type: ignore[assignment]
