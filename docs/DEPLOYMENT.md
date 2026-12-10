# Deployment & Operations Guide

## 1. Docker Quickstart

### Using `docker compose` (Build Locally or Pull GHCR)
```bash
mkdir -p custom_voices
docker compose up -d
```

Check health and discovered voices:
```bash
curl http://localhost:8000/health
curl http://localhost:8000/voices
```

### Using `docker run` with the Published GHCR Image
```bash
docker run -d \
  --name onnx-tts \
  --restart unless-stopped \
  -p 10200:10200 \
  -p 8000:8000 \
  -v $(pwd)/custom_voices:/voices:ro \
  -e DEFAULT_VOICE=en_US-lessac-low \
  -e ORT_INTRA_OP_THREADS=4 \
  ghcr.io/pwtoothless/onnx-tts:latest
```

---

## 2. Home Assistant Wyoming Setup

1. Start the `onnx-tts` container with port `10200` exposed.
2. In Home Assistant, go to **Settings -> Devices & Services -> Add Integration**.
3. Search for **Wyoming Protocol**.
4. Enter:
   - **Host**: IP or hostname of the Docker host (or `onnx-tts` on a shared Docker network).
   - **Port**: `10200`
5. Home Assistant automatically queries `Describe` and registers every Piper and Tiny-TTS voice discovered in `/voices` and `/app/voices`.
6. Assign your preferred voice in **Settings -> Voice Assistants**.

---

## 3. Environment Variables & CPU Tuning

| Variable | Default | Description |
| :--- | :--- | :--- |
| `VOICES_DIR` | `/voices` (local fallback `./voices`) | Primary custom voices directory (supports OS path-separator list) |
| `BUNDLED_VOICES_DIR` | `/app/voices` | Built-in offline voice directory inside the container |
| `INCLUDE_BUNDLED_VOICES` | `true` | Keep bundled `en_US-lessac-low` available even when `/voices` is mounted |
| `DEFAULT_VOICE` | *(auto)* | Voice ID used when requests omit a voice |
| `WYOMING_HOST` | `0.0.0.0` | Bind address for Wyoming TCP server |
| `WYOMING_PORT` | `10200` | Wyoming TCP port |
| `ENABLE_WYOMING` | `true` | Enable/disable Wyoming server |
| `HTTP_HOST` | `0.0.0.0` | Bind address for FastAPI HTTP server |
| `HTTP_PORT` | `8000` | HTTP REST port |
| `ENABLE_HTTP` | `true` | Enable/disable HTTP server |
| `ORT_INTRA_OP_THREADS` | `4` (or CPU count if smaller) | ONNX Runtime intra-op CPU threads (tune to physical cores) |
| `ORT_INTER_OP_THREADS` | `1` | ONNX Runtime inter-op threads (`1` is optimal for sequential VITS graphs) |
| `ORT_EXECUTION_MODE` | `sequential` | `sequential` or `parallel` |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` |

### CPU Tuning Notes
- For Raspberry Pi / Mini PCs (4 physical cores): `ORT_INTRA_OP_THREADS=4`, `ORT_INTER_OP_THREADS=1`, `ORT_EXECUTION_MODE=sequential`.
- Quantized INT8 voices (`scripts/quantize_onnx.py`) cut disk & RAM usage by ~65–70% and improve CPU cache locality on low-power CPUs.

---

## 4. Custom Voices Directory Layout

Any of the following layouts inside `./custom_voices` (mounted to `/voices`) are auto-discovered recursively:

```text
custom_voices/
├── my_piper_voice.onnx
├── my_piper_voice.onnx.json
├── narrator/
│   ├── narrator-int8.onnx
│   └── narrator-int8.onnx.json
└── my_tiny_tts_voice/
    ├── text_encoder.onnx
    ├── duration_predictor.onnx
    ├── flow.onnx
    ├── decoder.onnx
    └── tinytts.json          # optional
```

After adding or removing models at runtime, trigger hot-reload without restarting:
```bash
curl -X POST http://localhost:8000/voices/reload
```

---

## 5. CI/CD Pipeline (`dev` -> `main`)

- **`.github/workflows/test.yml`**: Runs on pushes to `dev` and PRs targeting `dev` or `main`:
  - Installs `espeak-ng`, runs the full `pytest` suite, executes a CLI synthesis smoke test against `voices/en_US-lessac-low.onnx`, and builds the `Dockerfile` + checks `/health`.
- **`.github/workflows/release.yml`**: Runs on merges/pushes to `main` (and `v*` tags):
  - Gates on the full `pytest` suite, then builds and pushes multi-arch (`linux/amd64`, `linux/arm64`) images to **`ghcr.io/pwtoothless/onnx-tts`** (`latest`, `main-<sha>`, and semver tags).
