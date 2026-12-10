"""Phonemization backends for Piper ONNX models (libespeak-ng ctypes + CLI fallback)."""

from __future__ import annotations

import ctypes
import ctypes.util
import logging
import os
import re
import shutil
import subprocess
import threading
import unicodedata
from pathlib import Path
from typing import Protocol

logger = logging.getLogger(__name__)

_ESPEAK_LOCK = threading.Lock()
_ESPEAK_LIB: ctypes.CDLL | None = None
_ESPEAK_INITIALIZED = False
_ESPEAK_INIT_DATA_PATH: str | None = None

_AUDIO_OUTPUT_SYNCHRONOUS = 0x02
_ESPEAK_CHARS_UTF8 = 1
_ESPEAK_PHONEMES_IPA = 0x02

_SENTENCE_END_PUNCT = {".", "!", "?"}
_CLAUSE_PUNCT = {",", ";", ":"}


class PhonemizerError(RuntimeError):
    """Raised when text cannot be phonemized (e.g., espeak-ng missing)."""


class Phonemizer(Protocol):
    """Protocol for converting text into per-sentence phoneme sequences."""

    def phonemize(self, text: str, voice: str = "en-us") -> list[list[str]]:
        """Return a list of sentences, each a list of phoneme characters/tokens."""


def _find_libespeak() -> str | None:
    candidates: list[str] = []
    found = ctypes.util.find_library("espeak-ng")
    if found:
        candidates.append(found)
    if os.name == "nt":
        candidates.extend(
            [
                "libespeak-ng.dll",
                r"C:\Program Files\eSpeak NG\libespeak-ng.dll",
                r"C:\Program Files (x86)\eSpeak NG\libespeak-ng.dll",
            ]
        )
    else:
        candidates.extend(
            [
                "libespeak-ng.so.1",
                "libespeak-ng.so",
                "libespeak-ng.dylib",
                "/opt/homebrew/lib/libespeak-ng.dylib",
                "/usr/local/lib/libespeak-ng.dylib",
            ]
        )

    for candidate in candidates:
        try:
            ctypes.CDLL(candidate)
            return candidate
        except OSError:
            continue
    return None


def _get_espeak_lib(data_path: str | None = None) -> ctypes.CDLL | None:
    global _ESPEAK_LIB, _ESPEAK_INITIALIZED, _ESPEAK_INIT_DATA_PATH

    if _ESPEAK_INITIALIZED and _ESPEAK_LIB is not None:
        return _ESPEAK_LIB

    lib_path = _find_libespeak()
    if lib_path is None:
        return None

    lib = ctypes.CDLL(lib_path)
    lib.espeak_Initialize.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    lib.espeak_Initialize.restype = ctypes.c_int

    lib.espeak_SetVoiceByName.argtypes = [ctypes.c_char_p]
    lib.espeak_SetVoiceByName.restype = ctypes.c_int

    lib.espeak_TextToPhonemes.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.espeak_TextToPhonemes.restype = ctypes.c_char_p

    raw_data = data_path.encode("utf-8") if data_path else None
    rc = lib.espeak_Initialize(_AUDIO_OUTPUT_SYNCHRONOUS, 0, raw_data, 0)
    if rc < 0:
        logger.warning("espeak_Initialize failed with code %s", rc)
        return None

    _ESPEAK_LIB = lib
    _ESPEAK_INITIALIZED = True
    _ESPEAK_INIT_DATA_PATH = data_path
    return lib


def _find_espeak_cli() -> str | None:
    binary = shutil.which("espeak-ng") or shutil.which("espeak")
    if binary:
        return binary
    if os.name == "nt":
        for path in (
            r"C:\Program Files\eSpeak NG\espeak-ng.exe",
            r"C:\Program Files (x86)\eSpeak NG\espeak-ng.exe",
        ):
            if Path(path).exists():
                return path
    return None


def _voice_candidates(voice: str) -> list[str]:
    cleaned = (voice or "en-us").strip()
    candidates = [cleaned, cleaned.replace("_", "-").lower()]
    if "-" in cleaned:
        candidates.append(cleaned.split("-")[0].lower())
    if "_" in cleaned:
        candidates.append(cleaned.split("_")[0].lower())
    candidates.append("en-us")
    deduped: list[str] = []
    for item in candidates:
        if item and item not in deduped:
            deduped.append(item)
    return deduped


def _phonemize_with_ctypes(
    lib: ctypes.CDLL, text: str, voice: str
) -> list[list[str]]:
    for candidate in _voice_candidates(voice):
        if lib.espeak_SetVoiceByName(candidate.encode("utf-8")) == 0:
            break
    else:
        raise PhonemizerError(f"Failed to select espeak-ng voice: {voice!r}")

    raw_bytes = text.encode("utf-8") + b"\x00"
    buf = ctypes.create_string_buffer(raw_bytes)
    base_addr = ctypes.addressof(buf)
    end_addr = base_addr + len(raw_bytes) - 1  # points to NUL terminator
    ptr = ctypes.c_void_p(base_addr)

    sentences: list[list[str]] = []
    current_sentence: list[str] = []

    while ptr.value and ptr.value < end_addr:
        prev_offset = ptr.value - base_addr
        res_bytes = lib.espeak_TextToPhonemes(
            ctypes.byref(ptr),
            _ESPEAK_CHARS_UTF8,
            _ESPEAK_PHONEMES_IPA,
        )
        next_offset = (ptr.value - base_addr) if ptr.value else (len(raw_bytes) - 1)
        if next_offset <= prev_offset:
            # Guard against infinite loops if pointer does not advance
            next_offset = len(raw_bytes) - 1
            ptr.value = end_addr

        consumed = raw_bytes[prev_offset:next_offset].decode("utf-8", errors="ignore")
        consumed_stripped = consumed.rstrip(" \t\r\n\"'”’)]}")
        trailing_char = consumed_stripped[-1] if consumed_stripped else ""

        clause_ipa = (
            res_bytes.decode("utf-8", errors="ignore").strip() if res_bytes else ""
        )
        if clause_ipa:
            # Collapse internal newlines/tabs while preserving single spaces
            clause_ipa = re.sub(r"\s+", " ", clause_ipa)
            normalized = unicodedata.normalize("NFD", clause_ipa)
            if current_sentence and current_sentence[-1] != " ":
                current_sentence.append(" ")
            current_sentence.extend(list(normalized))

        if trailing_char in _CLAUSE_PUNCT:
            if current_sentence:
                current_sentence.append(trailing_char)
        elif trailing_char in _SENTENCE_END_PUNCT:
            if current_sentence:
                current_sentence.append(trailing_char)
                sentences.append(current_sentence)
                current_sentence = []

    if current_sentence:
        sentences.append(current_sentence)

    return sentences


def _phonemize_with_cli(
    binary: str, text: str, voice: str, data_path: str | None = None
) -> list[list[str]]:
    sentences: list[list[str]] = []
    # Split on sentence-ending punctuation followed by whitespace or end of string
    # so decimals like 3.50 remain intact.
    raw_segments = re.findall(
        r"""[^.!?\n]+(?:[.!?]+(?:["'”’)\]}]+)?(?=\s|$)|\n|$)""",
        text,
    )
    if not raw_segments:
        raw_segments = [text]

    candidates = _voice_candidates(voice)
    selected_voice_idx = 0
    for segment in raw_segments:
        seg = segment.strip()
        if not seg:
            continue
        seg_no_close = seg.rstrip(" \t\r\n\"'”’)]}")
        trailing_punct = (
            seg_no_close[-1]
            if seg_no_close and seg_no_close[-1] in (_SENTENCE_END_PUNCT | _CLAUSE_PUNCT)
            else ""
        )

        proc: subprocess.CompletedProcess[str] | None = None
        for idx in range(selected_voice_idx, len(candidates)):
            cmd = [binary, "-q", "--ipa", "-v", candidates[idx], "--stdin"]
            if data_path:
                cmd.extend(["--path", data_path])
            proc = subprocess.run(
                cmd,
                input=seg,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if proc.returncode == 0:
                selected_voice_idx = idx
                break
        if proc is None or proc.returncode != 0:
            err = proc.stderr.strip() if proc is not None else "unknown error"
            rc = proc.returncode if proc is not None else -1
            raise PhonemizerError(f"espeak-ng CLI failed ({rc}): {err}")

        ipa = re.sub(r"\s+", " ", proc.stdout.strip())
        if not ipa:
            continue
        tokens = list(unicodedata.normalize("NFD", ipa))
        if trailing_punct and (not tokens or tokens[-1] != trailing_punct):
            tokens.append(trailing_punct)
        sentences.append(tokens)
    return sentences


class EspeakPhonemizer:
    """Thread-safe phonemizer using libespeak-ng ctypes or espeak-ng CLI."""

    def __init__(self, espeak_data_path: str | None = None) -> None:
        self.espeak_data_path = espeak_data_path

    def phonemize(self, text: str, voice: str = "en-us") -> list[list[str]]:
        cleaned = (text or "").strip()
        if not cleaned:
            return []

        with _ESPEAK_LOCK:
            lib = _get_espeak_lib(self.espeak_data_path)
            if lib is not None:
                return _phonemize_with_ctypes(lib, cleaned, voice)

        cli_bin = _find_espeak_cli()
        if cli_bin is not None:
            return _phonemize_with_cli(cli_bin, cleaned, voice, self.espeak_data_path)

        raise PhonemizerError(
            "espeak-ng is not installed or libespeak-ng could not be loaded. "
            "Install 'espeak-ng' / 'libespeak-ng1' (or run inside the Docker container)."
        )


class TextPhonemizer:
    """Direct character-based phonemizer for Piper models with phoneme_type='text'."""

    def phonemize(self, text: str, voice: str = "") -> list[list[str]]:
        cleaned = (text or "").strip()
        if not cleaned:
            return []
        segments = re.findall(
            r"""[^.!?\n]+(?:[.!?]+(?:["'”’)\]}]+)?(?=\s|$)|\n|$)""",
            cleaned,
        )
        if not segments:
            segments = [cleaned]
        sentences: list[list[str]] = []
        for seg in segments:
            s = seg.strip()
            if s:
                sentences.append(list(unicodedata.normalize("NFD", s)))
        return sentences
