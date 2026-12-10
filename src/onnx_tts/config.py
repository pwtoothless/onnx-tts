"""Environment-driven runtime configuration for onnx-tts."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: str | None, default: int, minimum: int = 0) -> int:
    if value is None or not value.strip():
        return default
    parsed = int(value.strip())
    return max(minimum, parsed)


def _default_voices_dirs() -> list[Path]:
    """Return ordered list of directories to scan for voices.

    User-mounted ``/voices`` (or ``VOICES_DIR``) always has highest priority.
    In Docker, ``/app/voices`` (or ``BUNDLED_VOICES_DIR``) provides the bundled
    offline voice even when the user mounts an empty host folder to ``/voices``.
    When running locally from a source checkout, falls back to ``./voices``.
    """
    dirs: list[Path] = []
    env_voices = os.getenv("VOICES_DIR")
    if env_voices:
        for raw in env_voices.split(os.pathsep):
            cleaned = raw.strip()
            if cleaned:
                dirs.append(Path(cleaned))
    else:
        container_voices = Path("/voices")
        local_voices = Path("voices")
        if container_voices.exists():
            dirs.append(container_voices)
        elif local_voices.exists():
            dirs.append(local_voices)
        else:
            dirs.append(local_voices)

    include_bundled = _parse_bool(os.getenv("INCLUDE_BUNDLED_VOICES"), True)
    if include_bundled:
        bundled_env = os.getenv("BUNDLED_VOICES_DIR")
        bundled_candidates = (
            [Path(bundled_env)]
            if bundled_env
            else [Path("/app/voices"), Path("voices")]
        )
        for candidate in bundled_candidates:
            if candidate.exists() and candidate.resolve() not in {
                d.resolve() for d in dirs if d.exists()
            } and candidate not in dirs:
                dirs.append(candidate)

    return dirs


@dataclass(slots=True)
class Settings:
    """Runtime configuration populated from environment variables."""

    voices_dirs: list[Path] = field(default_factory=_default_voices_dirs)
    default_voice: str | None = field(
        default_factory=lambda: (os.getenv("DEFAULT_VOICE") or "").strip() or None
    )

    wyoming_host: str = field(
        default_factory=lambda: os.getenv("WYOMING_HOST", "0.0.0.0")
    )
    wyoming_port: int = field(
        default_factory=lambda: _parse_int(os.getenv("WYOMING_PORT"), 10200, 1)
    )
    enable_wyoming: bool = field(
        default_factory=lambda: _parse_bool(os.getenv("ENABLE_WYOMING"), True)
    )

    http_host: str = field(
        default_factory=lambda: os.getenv("HTTP_HOST", "0.0.0.0")
    )
    http_port: int = field(
        default_factory=lambda: _parse_int(os.getenv("HTTP_PORT"), 8000, 1)
    )
    enable_http: bool = field(
        default_factory=lambda: _parse_bool(os.getenv("ENABLE_HTTP"), True)
    )

    ort_intra_op_threads: int = field(
        default_factory=lambda: _parse_int(
            os.getenv("ORT_INTRA_OP_THREADS"), min(4, os.cpu_count() or 4), 0
        )
    )
    ort_inter_op_threads: int = field(
        default_factory=lambda: _parse_int(os.getenv("ORT_INTER_OP_THREADS"), 1, 0)
    )
    ort_execution_mode: str = field(
        default_factory=lambda: os.getenv("ORT_EXECUTION_MODE", "sequential").strip().lower()
    )

    espeak_data_path: str | None = field(
        default_factory=lambda: (os.getenv("ESPEAK_DATA_PATH") or "").strip() or None
    )
    log_level: str = field(
        default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").strip().upper()
    )

    @classmethod
    def from_env(cls) -> "Settings":
        return cls()
