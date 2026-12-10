"""Command-line entrypoint for onnx-tts."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path

from onnx_tts.config import Settings
from onnx_tts.registry import VoiceRegistry
from onnx_tts.servers.http_server import run_http_server
from onnx_tts.servers.wyoming_server import run_wyoming_server

logger = logging.getLogger("onnx_tts")


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def _apply_common_overrides(args: argparse.Namespace, settings: Settings) -> Settings:
    if getattr(args, "voices_dir", None):
        dirs = [Path(p) for p in args.voices_dir]
        # Keep bundled fallback if explicitly requested or present
        for extra in settings.voices_dirs:
            if extra not in dirs and extra.exists():
                dirs.append(extra)
        settings.voices_dirs = dirs
    if getattr(args, "default_voice", None):
        settings.default_voice = args.default_voice
    return settings


async def _serve_async(settings: Settings) -> None:
    registry = VoiceRegistry(settings)
    if registry.default_voice_id:
        try:
            registry.warm_default()
        except Exception as exc:
            logger.warning("Failed to warm default voice: %s", exc)
    else:
        logger.warning(
            "No voices discovered in %s. Mount voices into /voices and call POST /voices/reload.",
            [str(d) for d in settings.voices_dirs],
        )

    tasks = []
    if settings.enable_wyoming:
        tasks.append(run_wyoming_server(registry, settings))
    if settings.enable_http:
        tasks.append(run_http_server(registry, settings))

    if not tasks:
        raise RuntimeError("Both Wyoming and HTTP servers are disabled; nothing to serve.")

    await asyncio.gather(*tasks)


def _cmd_serve(args: argparse.Namespace, settings: Settings) -> int:
    _apply_common_overrides(args, settings)
    if args.wyoming_port is not None:
        settings.wyoming_port = args.wyoming_port
    if args.http_port is not None:
        settings.http_port = args.http_port
    if args.no_wyoming:
        settings.enable_wyoming = False
    if args.no_http:
        settings.enable_http = False

    try:
        asyncio.run(_serve_async(settings))
    except KeyboardInterrupt:
        logger.info("Shutting down onnx-tts servers.")
    return 0


def _cmd_list_voices(args: argparse.Namespace, settings: Settings) -> int:
    _apply_common_overrides(args, settings)
    registry = VoiceRegistry(settings)
    voices = registry.list_voices()

    if args.json:
        payload = {
            "default_voice": registry.default_voice_id,
            "voices": [
                {
                    "id": v.id,
                    "engine": v.engine,
                    "language": v.language,
                    "sample_rate": v.sample_rate,
                    "num_speakers": v.num_speakers,
                    "speakers": v.speakers,
                    "quantized": v.quantized,
                    "path": str(v.path),
                }
                for v in voices
            ],
        }
        print(json.dumps(payload, indent=2))
        return 0

    if not voices:
        print(f"No voices found in: {[str(d) for d in settings.voices_dirs]}")
        return 0

    default_id = registry.default_voice_id
    for v in voices:
        marker = " (default)" if v.id == default_id else ""
        quant = " [INT8]" if v.quantized else ""
        print(
            f"- {v.id}{marker}{quant}: engine={v.engine}, lang={v.language}, "
            f"sr={v.sample_rate}Hz, speakers={v.num_speakers}, path={v.path}"
        )
    return 0


def _cmd_speak(args: argparse.Namespace, settings: Settings) -> int:
    _apply_common_overrides(args, settings)
    registry = VoiceRegistry(settings)
    engine = registry.get_engine(args.voice)
    result = engine.synthesize(
        args.text,
        speaker=args.speaker,
        length_scale=args.length_scale,
        noise_scale=args.noise_scale,
        noise_w=args.noise_w,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(result.to_wav_bytes())
    print(
        f"Wrote {out_path} ({result.duration_seconds:.2f}s, "
        f"{result.sample_rate} Hz, voice={engine.metadata.id})"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="onnx-tts",
        description="CPU-optimized ONNX TTS runtime (Wyoming TCP + HTTP REST)",
    )
    sub = parser.add_subparsers(dest="command")

    p_serve = sub.add_parser("serve", help="Run Wyoming TCP and HTTP REST servers")
    p_serve.add_argument("--voices-dir", action="append", help="Additional/override voices directory")
    p_serve.add_argument("--default-voice", help="Default voice ID")
    p_serve.add_argument("--wyoming-port", type=int, help="Wyoming TCP port (default 10200)")
    p_serve.add_argument("--http-port", type=int, help="HTTP REST port (default 8000)")
    p_serve.add_argument("--no-wyoming", action="store_true", help="Disable Wyoming server")
    p_serve.add_argument("--no-http", action="store_true", help="Disable HTTP server")

    p_list = sub.add_parser("list-voices", help="List discovered voices")
    p_list.add_argument("--voices-dir", action="append", help="Voices directory to scan")
    p_list.add_argument("--json", action="store_true", help="Output JSON")

    p_speak = sub.add_parser("speak", help="Synthesize text to a WAV file")
    p_speak.add_argument("--text", required=True, help="Text to synthesize")
    p_speak.add_argument("--voice", help="Voice ID (defaults to DEFAULT_VOICE)")
    p_speak.add_argument("--speaker", help="Speaker name or ID")
    p_speak.add_argument("--out", default="output.wav", help="Output WAV path")
    p_speak.add_argument("--length-scale", type=float, help="Duration scale")
    p_speak.add_argument("--noise-scale", type=float, help="Generator noise scale")
    p_speak.add_argument("--noise-w", type=float, help="Phoneme duration noise")
    p_speak.add_argument("--voices-dir", action="append", help="Voices directory to scan")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if not raw_argv:
        raw_argv = ["serve"]
    args = parser.parse_args(raw_argv)

    settings = Settings.from_env()
    _configure_logging(settings.log_level)

    if args.command == "serve":
        return _cmd_serve(args, settings)
    if args.command == "list-voices":
        return _cmd_list_voices(args, settings)
    if args.command == "speak":
        return _cmd_speak(args, settings)

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
