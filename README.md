# onnx-tts

A CPU-optimized Python **ONNX Text-to-Speech runtime** built for Docker that exposes both a **Home Assistant Wyoming TCP server (`:10200`)** and an **HTTP REST API (`:8000`)** simultaneously—with a bundled offline voice out of the box, auto-discovery for custom voices, INT8 quantization tooling, and a complete local GPU training guide.

## Features

- **Dual Server Architecture**:
  - **Wyoming TCP (`:10200`)**: Drop-in Home Assistant TTS integration (`Describe` / `Synthesize` / chunked `AudioStart` -> `AudioChunk` -> `AudioStop`).
  - **HTTP REST (`:8000`)**: FastAPI endpoints (`/health`, `/voices`, `/voices/reload`, `/synthesize`, and OpenAI-compatible `/v1/audio/speech`).
- **Two ONNX Engine Backends**:
  - **Piper ONNX** (`<voice>.onnx` + `<voice>.onnx.json`) using system `espeak-ng` (`libespeak-ng` ctypes + CLI fallback).
  - **Tiny-TTS 4-File Split** (`text_encoder.onnx`, `duration_predictor.onnx`, `flow.onnx`, `decoder.onnx` at 44.1 kHz) with dynamic tensor inspection, offline CMUdict/rule G2P, and optional `tinytts.json` overrides.
- **Works Offline Out-of-the-Box**: Includes [`voices/en_US-lessac-low.onnx`](voices/en_US-lessac-low.onnx) (~63 MB) committed directly in the repo so synthesis works immediately after `git clone`.
- **Auto-Discovery & Hot Reload**: Mount custom voices into `/voices` without hiding the bundled voice; reload at runtime via `POST /voices/reload`.
- **INT8 Quantization**: Shrink Piper or Tiny-TTS ONNX models by ~65–70% with [`scripts/quantize_onnx.py`](scripts/quantize_onnx.py).
- **Local Voice Training Pipeline**: Step-by-step WSL2/Linux GPU guide ([`docs/TRAINING.md`](docs/TRAINING.md)) tuned for 8 GB VRAM GPUs (e.g., RTX 3060 Ti).

---

## Quickstart (Docker)

### 1. Run with `docker compose`
```bash
git clone https://github.com/pwtoothless/onnx-tts.git
cd onnx-tts
mkdir -p custom_voices
docker compose up -d --build
```

Or pull the pre-built multi-arch image (`linux/amd64`, `linux/arm64`) from GitHub Container Registry:
```bash
docker run -d \
  --name onnx-tts \
  -p 10200:10200 \
  -p 8000:8000 \
  -v $(pwd)/custom_voices:/voices:ro \
  ghcr.io/pwtoothless/onnx-tts:latest
```

### 2. Test HTTP Synthesis
```bash
curl http://localhost:8000/health
curl http://localhost:8000/voices

curl -X POST http://localhost:8000/synthesize \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello from ONNX TTS running on CPU!"}' \
  --output hello.wav
```

OpenAI-compatible endpoint:
```bash
curl -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model": "onnx-tts", "input": "Testing OpenAI speech compatibility.", "voice": "default", "speed": 1.0}' \
  --output speech.wav
```

### 3. Connect Home Assistant (Wyoming)
1. In Home Assistant, open **Settings -> Devices & Services -> Add Integration -> Wyoming Protocol**.
2. Enter your Docker host IP and port **`10200`**.
3. All voices in `/voices` and `/app/voices` appear automatically in Home Assistant's Voice Assistant settings.

---

## Adding Your Own ONNX Voices

Place custom models inside `./custom_voices` (mounted to `/voices` in Docker):

- **Piper format**: drop `<name>.onnx` and `<name>.onnx.json` into `./custom_voices/`.
- **Tiny-TTS 4-file split format**: drop a folder `./custom_voices/<name>/` containing `text_encoder.onnx`, `duration_predictor.onnx`, `flow.onnx`, and `decoder.onnx` (plus optional `tinytts.json`).

Set the default voice via environment variable:
```yaml
environment:
  - DEFAULT_VOICE=my_custom_voice
```
Or reload dynamically without restarting:
```bash
curl -X POST http://localhost:8000/voices/reload
```

---

## Shrink Models with INT8 Quantization

Reduce storage and memory usage by ~65–70% (e.g., `63.2 MB` -> `18.7 MB` for `en_US-lessac-low`):

```bash
python scripts/quantize_onnx.py \
  --input custom_voices/my_voice.onnx \
  --output custom_voices/my_voice-int8.onnx \
  --verify
```

For Tiny-TTS 4-file split directories:
```bash
python scripts/quantize_onnx.py \
  --input custom_voices/my_tiny_voice \
  --mode tiny_tts \
  --verify
```

---

## Local Python Usage & CLI

Requires Python 3.11+ and `espeak-ng` installed on the host:
```bash
pip install -e ".[dev]"
onnx-tts list-voices
onnx-tts speak --text "Hello world" --out hello.wav
onnx-tts serve
```

---

## Documentation

- [**Custom Voice Training Guide (WSL2 / RTX 3060 Ti 8GB)**](docs/TRAINING.md) — Dataset preparation, fine-tuning `piper1-gpl`, ONNX export, INT8 quantization, and Tiny-TTS split export.
- [**API & Protocol Reference**](docs/API.md) — Wyoming events, HTTP REST endpoints, CLI flags, and voice config schemas.
- [**Deployment & Operations Guide**](docs/DEPLOYMENT.md) — Home Assistant setup, CPU thread-tuning (`ORT_INTRA_OP_THREADS`), volume layouts, and CI/CD details.
