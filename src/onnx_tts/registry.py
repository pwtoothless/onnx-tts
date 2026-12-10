"""Voice discovery, metadata caching, and lazy ONNX engine management."""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Any

from onnx_tts.config import Settings
from onnx_tts.engines.base import (
    TtsEngine,
    VoiceMetadata,
    detect_quantized_name_or_model,
)
from onnx_tts.engines.piper import PiperOnnxEngine
from onnx_tts.engines.tiny_tts import TinyTtsSplitEngine, is_tiny_tts_dir

logger = logging.getLogger(__name__)


class VoiceNotFoundError(KeyError):
    """Raised when a requested voice ID does not exist in the registry."""


class VoiceRegistry:
    """Scans voice directories and lazily loads Piper and Tiny-TTS engines."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.RLock()
        self._voices: dict[str, VoiceMetadata] = {}
        self._config_paths: dict[str, Path] = {}
        self._engines: dict[str, TtsEngine] = {}
        self.refresh()

    def _read_piper_metadata(
        self, voice_id: str, onnx_path: Path, json_path: Path
    ) -> VoiceMetadata | None:
        try:
            with json_path.open("r", encoding="utf-8") as f:
                cfg: dict[str, Any] = json.load(f)
        except Exception as exc:
            logger.warning("Skipping invalid Piper config %s: %s", json_path, exc)
            return None

        if "phoneme_id_map" not in cfg:
            logger.warning(
                "Skipping %s: missing 'phoneme_id_map' in %s", onnx_path, json_path
            )
            return None

        audio_cfg = cfg.get("audio", {})
        sample_rate = int(audio_cfg.get("sample_rate", 22050))
        espeak_voice = str(cfg.get("espeak", {}).get("voice", "en-us"))
        lang_cfg = cfg.get("language", {})
        if isinstance(lang_cfg, dict):
            language = str(lang_cfg.get("code") or espeak_voice or "en_US")
        else:
            language = str(lang_cfg or espeak_voice or "en_US")

        speaker_id_map = {
            str(k): int(v) for k, v in (cfg.get("speaker_id_map") or {}).items()
        }
        num_speakers = int(cfg.get("num_speakers", 1))
        dataset = str(cfg.get("dataset", "")).strip()
        quality = str(audio_cfg.get("quality", "")).strip()
        parts = [p for p in (dataset, quality) if p]
        description = f"Piper ONNX ({', '.join(parts)})" if parts else "Piper ONNX"

        return VoiceMetadata(
            id=voice_id,
            engine="piper",
            path=onnx_path,
            language=language,
            sample_rate=sample_rate,
            speakers=speaker_id_map,
            num_speakers=num_speakers,
            quantized=detect_quantized_name_or_model(onnx_path),
            description=description,
        )

    def _read_tiny_tts_metadata(
        self, voice_id: str, model_dir: Path
    ) -> VoiceMetadata:
        override_path = model_dir / "tinytts.json"
        override: dict[str, Any] = {}
        if override_path.is_file():
            try:
                with override_path.open("r", encoding="utf-8") as f:
                    override = json.load(f)
            except Exception as exc:
                logger.warning("Failed to parse %s: %s", override_path, exc)

        sample_rate = int(override.get("sample_rate", 44100))
        lang_code = str(override.get("language", "EN")).upper()
        language = "en_US" if lang_code == "EN" else lang_code.lower()
        raw_speakers = override.get("speaker_id_map") or override.get("speakers") or {}
        if isinstance(raw_speakers, list):
            speakers = {str(name): idx for idx, name in enumerate(raw_speakers)}
        else:
            speakers = {str(k): int(v) for k, v in raw_speakers.items()}
        num_speakers = max(1, int(override.get("num_speakers", len(speakers) or 1)))
        description = str(
            override.get("description", f"Tiny-TTS 4-file split ({sample_rate} Hz)")
        )

        return VoiceMetadata(
            id=voice_id,
            engine="tiny_tts",
            path=model_dir,
            language=language,
            sample_rate=sample_rate,
            speakers=speakers,
            num_speakers=num_speakers,
            quantized=detect_quantized_name_or_model(model_dir),
            description=description,
        )

    def refresh(self) -> list[VoiceMetadata]:
        """Re-scan configured voice directories and update the voice catalog."""
        discovered: dict[str, VoiceMetadata] = {}
        config_paths: dict[str, Path] = {}

        for base_dir in self.settings.voices_dirs:
            if not base_dir.exists():
                continue

            for root_str, dirnames, filenames in os.walk(base_dir):
                root = Path(root_str)
                dirnames.sort()
                filenames.sort()

                # Check if current directory itself is a Tiny-TTS 4-file bundle
                if root != base_dir and is_tiny_tts_dir(root):
                    vid = root.name
                    if vid not in discovered:
                        discovered[vid] = self._read_tiny_tts_metadata(vid, root)
                    dirnames.clear()  # Do not descend into a Tiny-TTS bundle
                    continue

                # Also skip subdirs that are Tiny-TTS bundles after registering them
                remaining_dirs: list[str] = []
                for dname in dirnames:
                    subdir = root / dname
                    if is_tiny_tts_dir(subdir):
                        vid = subdir.name
                        if vid not in discovered:
                            discovered[vid] = self._read_tiny_tts_metadata(vid, subdir)
                    else:
                        remaining_dirs.append(dname)
                dirnames[:] = remaining_dirs

                # Register Piper *.onnx + *.onnx.json pairs in this directory
                for fname in filenames:
                    if not fname.endswith(".onnx"):
                        continue
                    onnx_path = root / fname
                    json_path = Path(f"{onnx_path}.json")
                    if not json_path.is_file():
                        logger.warning(
                            "Ignoring %s: missing matching config %s",
                            onnx_path,
                            json_path.name,
                        )
                        continue
                    vid = onnx_path.stem
                    if vid in discovered:
                        logger.debug(
                            "Voice ID %r already registered from higher-priority dir; skipping %s",
                            vid,
                            onnx_path,
                        )
                        continue
                    meta = self._read_piper_metadata(vid, onnx_path, json_path)
                    if meta is not None:
                        discovered[vid] = meta
                        config_paths[vid] = json_path

        with self._lock:
            # Close engines whose path changed or disappeared
            for vid in list(self._engines.keys()):
                old_meta = self._voices.get(vid)
                new_meta = discovered.get(vid)
                if new_meta is None or (old_meta and old_meta.path != new_meta.path):
                    try:
                        self._engines[vid].close()
                    except Exception:
                        pass
                    del self._engines[vid]

            self._voices = dict(sorted(discovered.items(), key=lambda kv: kv[0]))
            self._config_paths = config_paths

        logger.info(
            "Discovered %d voice(s): %s",
            len(self._voices),
            list(self._voices.keys()),
        )
        return self.list_voices()

    def list_voices(self) -> list[VoiceMetadata]:
        with self._lock:
            return list(self._voices.values())

    @property
    def default_voice_id(self) -> str | None:
        with self._lock:
            if not self._voices:
                return None
            if self.settings.default_voice:
                if self.settings.default_voice in self._voices:
                    return self.settings.default_voice
                logger.warning(
                    "Configured DEFAULT_VOICE=%r was not found; falling back to first available voice",
                    self.settings.default_voice,
                )
            if "en_US-lessac-low" in self._voices:
                return "en_US-lessac-low"
            return next(iter(self._voices))

    def resolve_voice_id(self, requested: str | None = None) -> str:
        with self._lock:
            if requested and requested.strip():
                vid = requested.strip()
                if vid in self._voices:
                    return vid
                # Case-insensitive fallback match
                lower = vid.lower()
                for candidate in self._voices:
                    if candidate.lower() == lower:
                        return candidate
                raise VoiceNotFoundError(
                    f"Voice {vid!r} not found. Available voices: {list(self._voices.keys())}"
                )

            default_id = self.default_voice_id
            if default_id is None:
                raise VoiceNotFoundError(
                    "No TTS voices discovered in configured directories."
                )
            return default_id

    def get_metadata(self, voice_id: str | None = None) -> VoiceMetadata:
        vid = self.resolve_voice_id(voice_id)
        with self._lock:
            return self._voices[vid]

    def get_engine(self, voice_id: str | None = None) -> TtsEngine:
        vid = self.resolve_voice_id(voice_id)
        with self._lock:
            if vid in self._engines:
                return self._engines[vid]

            meta = self._voices[vid]
            logger.info("Loading %s engine for voice %r from %s", meta.engine, vid, meta.path)
            if meta.engine == "piper":
                cfg_path = self._config_paths[vid]
                engine: TtsEngine = PiperOnnxEngine(
                    model_path=meta.path,
                    config_path=cfg_path,
                    settings=self.settings,
                    voice_id=vid,
                )
            elif meta.engine == "tiny_tts":
                engine = TinyTtsSplitEngine(
                    model_dir=meta.path,
                    settings=self.settings,
                    voice_id=vid,
                )
            else:
                raise ValueError(f"Unsupported engine type: {meta.engine}")

            self._engines[vid] = engine
            return engine

    def warm_default(self) -> None:
        """Pre-load the default voice into memory if available."""
        default_id = self.default_voice_id
        if default_id is not None:
            self.get_engine(default_id)
