"""Tiny-TTS 4-file split ONNX inference engine."""

from __future__ import annotations

import json
import logging
import re
import threading
from pathlib import Path
from typing import Any

import cmudict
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

logger = logging.getLogger(__name__)

TINY_TTS_REQUIRED_FILES = (
    "text_encoder.onnx",
    "duration_predictor.onnx",
    "flow.onnx",
    "decoder.onnx",
)

# Standard tronghieuit/tiny-tts symbol table (tiny_tts/text/symbols.py)
_PUNCTUATION = ["!", "?", "…", ",", ".", "'", "-", "¿", "¡"]
_PU_SYMBOLS = _PUNCTUATION + ["SP", "UNK"]
_PAD = "_"

_ZH_SYMBOLS = [
    "E", "En", "a", "ai", "an", "ang", "ao", "b", "c", "ch", "d", "e", "ei",
    "en", "eng", "er", "f", "g", "h", "i", "i0", "ia", "ian", "iang", "iao",
    "ie", "in", "ing", "iong", "ir", "iu", "j", "k", "l", "m", "n", "o", "ong",
    "ou", "p", "q", "r", "s", "sh", "t", "u", "ua", "uai", "uan", "uang", "ui",
    "un", "uo", "v", "van", "ve", "vn", "w", "x", "y", "z", "zh", "AA", "EE",
    "OO",
]
_JA_SYMBOLS = [
    "N", "a", "a:", "b", "by", "ch", "d", "dy", "e", "e:", "f", "g", "gy",
    "h", "hy", "i", "i:", "j", "k", "ky", "m", "my", "n", "ny", "o", "o:",
    "p", "py", "q", "r", "ry", "s", "sh", "t", "ts", "ty", "u", "u:", "w",
    "y", "z", "zy",
]
_EN_SYMBOLS = [
    "aa", "ae", "ah", "ao", "aw", "ay", "b", "ch", "d", "dh", "eh", "er",
    "ey", "f", "g", "hh", "ih", "iy", "jh", "k", "l", "m", "n", "ng", "ow",
    "oy", "p", "r", "s", "sh", "t", "th", "uh", "uw", "V", "w", "y", "z", "zh",
]
_KR_SYMBOLS = [
    "ᄌ", "ᅥ", "ᆫ", "ᅦ", "ᄋ", "ᅵ", "ᄅ", "ᅴ", "ᄀ", "ᅡ", "ᄎ", "ᅪ", "ᄑ", "ᅩ",
    "ᄐ", "ᄃ", "ᅢ", "ᅮ", "ᆼ", "ᅳ", "ᄒ", "ᄆ", "ᆯ", "ᆷ", "ᄂ", "ᄇ", "ᄉ", "ᆮ",
    "ᄁ", "ᅬ", "ᅣ", "ᄄ", "ᆨ", "ᄍ", "ᅧ", "ᄏ", "ᆸ", "ᅭ", "(", "ᄊ", ")", "ᅲ",
    "ᅨ", "ᄈ", "ᅱ", "ᅯ", "ᅫ", "ᅰ", "ᅤ", "~", "\\", "[", "]", "/", "^", ":",
    "ㄸ", "*",
]
_ES_SYMBOLS = [
    "N", "Q", "a", "b", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n",
    "o", "p", "s", "t", "u", "v", "w", "x", "y", "z", "ɑ", "æ", "ʃ", "ʑ", "ç",
    "ɯ", "ɪ", "ɔ", "ɛ", "ɹ", "ð", "ə", "ɫ", "ɥ", "ɸ", "ʊ", "ɾ", "ʒ", "θ", "β",
    "ŋ", "ɦ", "ɡ", "r", "ɲ", "ʝ", "ɣ", "ʎ", "ˈ", "ˌ", "ː",
]
_FR_SYMBOLS = ["\u0303", "œ", "ø", "ʁ", "ɒ", "ʌ", "ɜ", "ɐ"]
_DE_SYMBOLS = ["ʏ", "̩"]
_RU_SYMBOLS = ["ɭ", "ʲ", "ɕ", "\"", "ɵ", "^", "ɬ"]

_NORMAL_SYMBOLS = sorted(
    set(
        _ZH_SYMBOLS
        + _JA_SYMBOLS
        + _EN_SYMBOLS
        + _KR_SYMBOLS
        + _ES_SYMBOLS
        + _FR_SYMBOLS
        + _DE_SYMBOLS
        + _RU_SYMBOLS
    )
)
DEFAULT_TINYTTS_SYMBOLS: list[str] = [_PAD] + _NORMAL_SYMBOLS + _PU_SYMBOLS

LANGUAGE_ID_MAP: dict[str, int] = {
    "ZH": 0,
    "JP": 1,
    "EN": 2,
    "ZH_MIX_EN": 3,
    "KR": 4,
    "ES": 5,
    "SP": 5,
    "FR": 6,
    "DE": 7,
    "RU": 8,
    "VI": 9,
}

LANGUAGE_TONE_START_MAP: dict[str, int] = {
    "ZH": 0,
    "ZH_MIX_EN": 0,
    "JP": 6,
    "EN": 7,
    "KR": 11,
    "ES": 12,
    "SP": 12,
    "FR": 13,
    "DE": 14,
    "RU": 15,
    "VI": 16,
}

_PUNCT_MAP = {
    "：": ",",
    "；": ",",
    ";": ",",
    ":": ",",
    "，": ",",
    "。": ".",
    "！": "!",
    "？": "?",
    "\n": ".",
    "·": ",",
    "、": ",",
    "...": "…",
    "—": "-",
    "–": "-",
    "v": "V",
}

_ONES = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
]
_TENS = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
]

_CMU_LOCK = threading.Lock()
_CMU_DICT: dict[str, list[list[str]]] | None = None

_FALLBACK_LETTER_PHONES: dict[str, list[str]] = {
    "a": ["AE1"],
    "b": ["B"],
    "c": ["K"],
    "d": ["D"],
    "e": ["EH1"],
    "f": ["F"],
    "g": ["G"],
    "h": ["HH"],
    "i": ["IH1"],
    "j": ["JH"],
    "k": ["K"],
    "l": ["L"],
    "m": ["M"],
    "n": ["N"],
    "o": ["AA1"],
    "p": ["P"],
    "q": ["K"],
    "r": ["R"],
    "s": ["S"],
    "t": ["T"],
    "u": ["AH1"],
    "v": ["V"],
    "w": ["W"],
    "x": ["K", "S"],
    "y": ["Y"],
    "z": ["Z"],
}

_DIGRAPH_RULES: list[tuple[str, list[str]]] = [
    ("tion", ["SH", "AH0", "N"]),
    ("sion", ["ZH", "AH0", "N"]),
    ("ch", ["CH"]),
    ("sh", ["SH"]),
    ("th", ["TH"]),
    ("ph", ["F"]),
    ("ng", ["NG"]),
    ("qu", ["K", "W"]),
    ("oo", ["UW1"]),
    ("ee", ["IY1"]),
    ("ea", ["IY1"]),
    ("ai", ["EY1"]),
    ("ay", ["EY1"]),
    ("oa", ["OW1"]),
    ("ou", ["AW1"]),
    ("ow", ["OW1"]),
    ("oy", ["OY1"]),
    ("oi", ["OY1"]),
    ("er", ["ER0"]),
    ("or", ["AO1", "R"]),
    ("ar", ["AA1", "R"]),
    ("ck", ["K"]),
]


def _get_cmudict() -> dict[str, list[list[str]]]:
    global _CMU_DICT
    with _CMU_LOCK:
        if _CMU_DICT is None:
            _CMU_DICT = cmudict.dict()
        return _CMU_DICT


def _int_to_words(n: int) -> str:
    if n < 0:
        return "minus " + _int_to_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        ten, rem = divmod(n, 10)
        return _TENS[ten] + (f" {_ONES[rem]}" if rem else "")
    if n < 1000:
        hundreds, rem = divmod(n, 100)
        return f"{_ONES[hundreds]} hundred" + (f" {_int_to_words(rem)}" if rem else "")
    if n < 1_000_000:
        thousands, rem = divmod(n, 1000)
        return f"{_int_to_words(thousands)} thousand" + (
            f" {_int_to_words(rem)}" if rem else ""
        )
    return " ".join(_ONES[int(d)] for d in str(n))


def _normalize_english_text(text: str) -> str:
    text = text.replace("...", "…")
    text = re.sub(
        r"\b(\d{1,3}(?:,\d{3})+)\b",
        lambda m: _int_to_words(int(m.group(1).replace(",", ""))),
        text,
    )
    text = re.sub(
        r"\b(\d+)\.(\d+)\b",
        lambda m: f"{_int_to_words(int(m.group(1)))} point "
        + " ".join(_ONES[int(d)] for d in m.group(2)),
        text,
    )
    text = re.sub(r"\b\d+\b", lambda m: _int_to_words(int(m.group(0))), text)
    return re.sub(r"\s+", " ", text).strip()


def _fallback_oov_word(word: str) -> list[str]:
    lower = re.sub(r"[^a-z]", "", word.lower())
    phones: list[str] = []
    idx = 0
    while idx < len(lower):
        matched = False
        for digraph, phs in _DIGRAPH_RULES:
            if lower.startswith(digraph, idx):
                phones.extend(phs)
                idx += len(digraph)
                matched = True
                break
        if not matched:
            phones.extend(_FALLBACK_LETTER_PHONES.get(lower[idx], []))
            idx += 1
    return phones or ["UNK"]


def _parse_arpabet_phone(phn: str) -> tuple[str, int]:
    tone = 0
    if phn and phn[-1].isdigit():
        tone = int(phn[-1]) + 1
        phn = phn[:-1]
    phn_lower = phn.lower()
    if phn_lower == "v":
        phn_lower = "V"
    return phn_lower, tone


def _insert_blanks(items: list[int], blank_id: int = 0) -> list[int]:
    result = [blank_id] * (len(items) * 2 + 1)
    result[1::2] = items
    return result


def _create_length_mask_np(lengths: np.ndarray, max_len: int | None = None) -> np.ndarray:
    if max_len is None:
        max_len = int(lengths.max())
    ids = np.arange(max_len, dtype=np.float32)
    return (ids[None, :] < lengths[:, None]).astype(np.float32)


def _compute_alignment_path_np(w_ceil: np.ndarray, attn_mask: np.ndarray) -> np.ndarray:
    """Vectorized monotonic alignment path computation."""
    T_y = attn_mask.shape[2]
    dur = w_ceil[:, 0, :]
    cum_dur = np.cumsum(dur, axis=1)
    cum_dur_prev = np.pad(cum_dur[:, :-1], ((0, 0), (1, 0)))

    frame_idx = np.arange(T_y, dtype=np.float32)[None, :, None]
    start = cum_dur_prev[:, None, :]
    end = cum_dur[:, None, :]
    attn = ((frame_idx >= start) & (frame_idx < end)).astype(np.float32)
    return attn[:, None, :, :] * attn_mask


def is_tiny_tts_dir(path: Path) -> bool:
    """Return True if directory contains all 4 required Tiny-TTS split ONNX files."""
    if not path.is_dir():
        return False
    return all((path / filename).is_file() for filename in TINY_TTS_REQUIRED_FILES)


class TinyTtsSplitEngine(TtsEngine):
    """Adapter for 4-file split Tiny-TTS (SynthesizerTrn) ONNX models."""

    def __init__(
        self,
        model_dir: Path,
        settings: Settings,
        voice_id: str | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.settings = settings
        self._lock = threading.Lock()

        missing = [
            name for name in TINY_TTS_REQUIRED_FILES if not (self.model_dir / name).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"Tiny-TTS directory {self.model_dir} is missing required files: {missing}"
            )

        override_path = self.model_dir / "tinytts.json"
        override: dict[str, Any] = {}
        if override_path.is_file():
            with override_path.open("r", encoding="utf-8") as f:
                override = json.load(f)

        self.sample_rate: int = int(override.get("sample_rate", 44100))
        self.symbols: list[str] = list(override.get("symbols", DEFAULT_TINYTTS_SYMBOLS))
        self.symbol_to_id: dict[str, int] = {s: i for i, s in enumerate(self.symbols)}
        self.add_blank: bool = bool(override.get("add_blank", True))
        self.language_code: str = str(override.get("language", "EN")).upper()
        self.language_id: int = int(
            override.get("language_id", LANGUAGE_ID_MAP.get(self.language_code, 2))
        )
        self.tone_start: int = int(
            override.get(
                "tone_start", LANGUAGE_TONE_START_MAP.get(self.language_code, 7)
            )
        )
        self.default_noise_scale: float = float(override.get("noise_scale", 0.667))
        self.default_length_scale: float = float(override.get("length_scale", 1.0))
        self.default_noise_w: float = float(override.get("noise_w", 0.8))
        self.bert_dim: int = int(override.get("bert_dim", 1024))
        self.ja_bert_dim: int = int(override.get("ja_bert_dim", 768))

        raw_speakers = override.get("speaker_id_map") or override.get("speakers") or {}
        if isinstance(raw_speakers, list):
            self.speaker_id_map = {str(name): idx for idx, name in enumerate(raw_speakers)}
        else:
            self.speaker_id_map = {str(k): int(v) for k, v in raw_speakers.items()}
        self.num_speakers: int = max(1, int(override.get("num_speakers", len(self.speaker_id_map) or 1)))

        description = str(
            override.get("description", f"Tiny-TTS 4-file split ({self.sample_rate} Hz)")
        )
        vid = voice_id or self.model_dir.name

        self.metadata = VoiceMetadata(
            id=vid,
            engine="tiny_tts",
            path=self.model_dir,
            language="en_US" if self.language_code == "EN" else self.language_code.lower(),
            sample_rate=self.sample_rate,
            speakers=self.speaker_id_map,
            num_speakers=self.num_speakers,
            quantized=detect_quantized_name_or_model(self.model_dir),
            description=description,
        )

        self._enc = create_cpu_session(self.model_dir / "text_encoder.onnx", settings)
        self._dp = create_cpu_session(self.model_dir / "duration_predictor.onnx", settings)
        self._flow = create_cpu_session(self.model_dir / "flow.onnx", settings)
        self._dec = create_cpu_session(self.model_dir / "decoder.onnx", settings)

        self._enc_inputs = {i.name: i for i in self._enc.get_inputs()}
        self._enc_outputs = [o.name for o in self._enc.get_outputs()]
        self._dp_inputs = {i.name: i for i in self._dp.get_inputs()}
        self._flow_inputs = {i.name: i for i in self._flow.get_inputs()}
        self._dec_inputs = {i.name: i for i in self._dec.get_inputs()}

    def text_to_ids(self, text: str) -> tuple[list[int], list[int], list[int]]:
        """Convert English text into Tiny-TTS (phone_ids, tone_ids, language_ids)."""
        normalized = _normalize_english_text(text)
        cmu = _get_cmudict()
        tokens = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?|[!?,.\-…;:]", normalized)

        phones: list[str] = []
        tones: list[int] = []

        for tok in tokens:
            mapped_punct = _PUNCT_MAP.get(tok, tok)
            if mapped_punct in self.symbol_to_id and mapped_punct in _PUNCTUATION:
                phones.append(mapped_punct)
                tones.append(0)
                continue

            word_key = tok.lower()
            entries = cmu.get(word_key)
            if not entries and "'" in word_key:
                entries = cmu.get(word_key.replace("'", ""))

            arpabet = entries[0] if entries else _fallback_oov_word(tok)
            for arp in arpabet:
                ph, tone = _parse_arpabet_phone(arp)
                ph = _PUNCT_MAP.get(ph, ph)
                if ph not in self.symbol_to_id:
                    ph = "UNK"
                phones.append(ph)
                tones.append(tone)

        if not phones:
            phones = ["UNK"]
            tones = [0]

        unk_id = self.symbol_to_id.get("UNK", 0)
        phone_ids = [self.symbol_to_id.get(p, unk_id) for p in phones]
        tone_ids = [t + self.tone_start for t in tones]
        lang_ids = [self.language_id for _ in phone_ids]

        if self.add_blank:
            blank_id = self.symbol_to_id.get(_PAD, 0)
            phone_ids = _insert_blanks(phone_ids, blank_id)
            tone_ids = _insert_blanks(tone_ids, 0)
            lang_ids = _insert_blanks(lang_ids, 0)

        return phone_ids, tone_ids, lang_ids

    def _resolve_speaker_id(self, speaker: str | int | None) -> int:
        if speaker is None:
            return 0
        if isinstance(speaker, int):
            return speaker
        s = str(speaker).strip()
        if s in self.speaker_id_map:
            return self.speaker_id_map[s]
        for k, v in self.speaker_id_map.items():
            if k.lower() == s.lower():
                return v
        if s.isdigit():
            return int(s)
        if not self.speaker_id_map:
            return 0
        raise ValueError(
            f"Unknown speaker {speaker!r} for Tiny-TTS voice {self.metadata.id!r}"
        )

    def _make_bert_tensor(self, input_name: str, dim: int, seq_len: int) -> np.ndarray:
        info = self._enc_inputs.get(input_name)
        if info is not None and len(info.shape) == 3 and info.shape[2] == dim:
            return np.zeros((1, seq_len, dim), dtype=np.float32)
        return np.zeros((1, dim, seq_len), dtype=np.float32)

    def _make_scalar_or_1d(self, inputs_map: dict[str, Any], name: str, val: float) -> np.ndarray:
        info = inputs_map.get(name)
        if info is not None and len(info.shape) == 0:
            return np.array(val, dtype=np.float32)
        return np.array([val], dtype=np.float32)

    def _build_encoder_feed(
        self,
        x: np.ndarray,
        x_len: np.ndarray,
        tone: np.ndarray,
        lang: np.ndarray,
        sid: np.ndarray,
    ) -> dict[str, np.ndarray]:
        seq_len = int(x.shape[1])
        candidates: dict[str, np.ndarray] = {
            "phone_ids": x,
            "x": x,
            "input": x,
            "phone_lengths": x_len,
            "x_lengths": x_len,
            "input_lengths": x_len,
            "tone_ids": tone,
            "tone": tone,
            "language_ids": lang,
            "language": lang,
            "speaker_id": sid,
            "sid": sid,
            "bert": self._make_bert_tensor("bert", self.bert_dim, seq_len),
            "ja_bert": self._make_bert_tensor("ja_bert", self.ja_bert_dim, seq_len),
        }
        feed: dict[str, np.ndarray] = {}
        for name in self._enc_inputs:
            if name in candidates:
                feed[name] = candidates[name]
        return feed

    def _unpack_encoder_outputs(
        self, outputs: list[np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        by_name = dict(zip(self._enc_outputs, outputs))
        x_enc = by_name.get("x_enc", by_name.get("x_out", by_name.get("x", outputs[0])))
        m_p = by_name.get("m_p", by_name.get("m", outputs[1]))
        logs_p = by_name.get("logs_p", by_name.get("logs", outputs[2]))
        x_mask = by_name.get("x_mask", outputs[3])
        g = by_name.get("g", outputs[4] if len(outputs) > 4 else None)
        return (
            np.asarray(x_enc, dtype=np.float32),
            np.asarray(m_p, dtype=np.float32),
            np.asarray(logs_p, dtype=np.float32),
            np.asarray(x_mask, dtype=np.float32),
            np.asarray(g, dtype=np.float32) if g is not None else None,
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

        sid_val = self._resolve_speaker_id(speaker)
        n_scale = float(self.default_noise_scale if noise_scale is None else noise_scale)
        l_scale = float(self.default_length_scale if length_scale is None else length_scale)
        n_w = float(self.default_noise_w if noise_w is None else noise_w)

        phone_ids, tone_ids, lang_ids = self.text_to_ids(cleaned)
        seq_len = len(phone_ids)

        x = np.array(phone_ids, dtype=np.int64)[None, :]
        x_len = np.array([seq_len], dtype=np.int64)
        tone = np.array(tone_ids, dtype=np.int64)[None, :]
        lang = np.array(lang_ids, dtype=np.int64)[None, :]
        sid = np.array([sid_val], dtype=np.int64)

        with self._lock:
            if any(s is None for s in (self._enc, self._dp, self._flow, self._dec)):
                raise RuntimeError(f"Tiny-TTS engine for voice {self.metadata.id!r} has been closed.")

            enc_feed = self._build_encoder_feed(x, x_len, tone, lang, sid)
            enc_outputs = self._enc.run(None, enc_feed)
            x_enc, m_p, logs_p, x_mask, g = self._unpack_encoder_outputs(enc_outputs)

            dp_candidates: dict[str, np.ndarray] = {
                "x": x_enc,
                "x_enc": x_enc,
                "x_mask": x_mask,
                "noise_scale_w": self._make_scalar_or_1d(self._dp_inputs, "noise_scale_w", n_w),
                "noise_scale": self._make_scalar_or_1d(self._dp_inputs, "noise_scale", n_w),
            }
            if g is not None:
                dp_candidates["g"] = g
            dp_feed = {k: dp_candidates[k] for k in self._dp_inputs if k in dp_candidates}
            logw = np.asarray(self._dp.run(None, dp_feed)[0], dtype=np.float32)

            w = np.exp(logw) * x_mask * l_scale
            w_ceil = np.ceil(w)
            y_len = max(1, int(w_ceil.sum()))
            y_lens = np.array([y_len], dtype=np.int64)

            y_mask = _create_length_mask_np(y_lens, y_len)[:, None, :]
            attn_mask = y_mask[:, :, :, None] * x_mask[:, :, None, :]
            attn = _compute_alignment_path_np(w_ceil, attn_mask)

            m_p_exp = np.matmul(attn[:, 0], m_p.transpose(0, 2, 1)).transpose(0, 2, 1)
            logs_p_exp = np.matmul(attn[:, 0], logs_p.transpose(0, 2, 1)).transpose(0, 2, 1)

            z_p = (
                m_p_exp
                + np.random.randn(*m_p_exp.shape).astype(np.float32)
                * np.exp(logs_p_exp)
                * n_scale
            ).astype(np.float32)

            flow_candidates: dict[str, np.ndarray] = {
                "z_p": z_p,
                "z": z_p,
                "y_mask": y_mask.astype(np.float32),
                "x_mask": y_mask.astype(np.float32),
            }
            if g is not None:
                flow_candidates["g"] = g
            flow_feed = {
                k: flow_candidates[k] for k in self._flow_inputs if k in flow_candidates
            }
            z = np.asarray(self._flow.run(None, flow_feed)[0], dtype=np.float32)

            z_masked = (z * y_mask).astype(np.float32)
            dec_candidates: dict[str, np.ndarray] = {
                "z": z_masked,
                "z_masked": z_masked,
            }
            if g is not None:
                dec_candidates["g"] = g
            dec_feed = {
                k: dec_candidates[k] for k in self._dec_inputs if k in dec_candidates
            }
            audio = np.asarray(self._dec.run(None, dec_feed)[0], dtype=np.float32)

        return SynthesisResult(
            pcm_bytes=float32_to_pcm16(audio),
            sample_rate=self.sample_rate,
            sample_width=2,
            channels=1,
        )

    def close(self) -> None:
        with self._lock:
            self._enc = None  # type: ignore[assignment]
            self._dp = None  # type: ignore[assignment]
            self._flow = None  # type: ignore[assignment]
            self._dec = None  # type: ignore[assignment]
