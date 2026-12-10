# API & Protocol Reference

`onnx-tts` exposes three interfaces backed by a shared `VoiceRegistry`:

1. **Wyoming TCP Server** (`0.0.0.0:10200`) — Drop-in Home Assistant TTS integration.
2. **HTTP REST API** (`0.0.0.0:8000`) — FastAPI endpoints + OpenAI-compatible `/v1/audio/speech`.
3. **CLI** (`onnx-tts`) — Server runner, voice listing, and one-shot WAV generation.

---

## 1. Wyoming TCP Protocol (Port `10200`)

Compatible with Home Assistant's **Wyoming Protocol** integration (`host: <docker-host>`, `port: 10200`).

### Supported Events
- **`Describe`** -> responds with **`Info`**:
  - Advertises a `TtsProgram` named `onnx-tts` containing every discovered Piper and Tiny-TTS voice (`TtsVoice`), its language (`en_US`, etc.), description, and any multi-speaker names (`TtsVoiceSpeaker`).
- **`Synthesize`** -> streams **`AudioStart`** -> chunked **`AudioChunk`** (1024 frames/chunk) -> **`AudioStop`**:
  - Uses `synth.voice.name` if provided, otherwise falls back to `DEFAULT_VOICE` (or the first discovered voice).
  - Supports `synth.voice.speaker` for multi-speaker models.
  - Emits a Wyoming `Error` event if an unknown voice is requested or synthesis fails.

---

## 2. HTTP REST API (Port `8000`)

Interactive OpenAPI/Swagger docs are also served at `http://localhost:8000/docs`.

### `GET /health`
Readiness & liveness check.

**Response (`200 OK`)**:
```json
{
  "status": "ok",
  "version": "0.1.0",
  "voices_count": 1,
  "default_voice": "en_US-lessac-low",
  "ort_providers": ["CPUExecutionProvider"],
  "wyoming_enabled": true,
  "wyoming_port": 10200
}
```

### `GET /voices`
Lists all discovered Piper and Tiny-TTS voices.

**Response (`200 OK`)**:
```json
{
  "default_voice": "en_US-lessac-low",
  "voices": [
    {
      "id": "en_US-lessac-low",
      "engine": "piper",
      "language": "en_US",
      "sample_rate": 16000,
      "speakers": {},
      "num_speakers": 1,
      "quantized": false,
      "description": "Piper ONNX (lessac, low)"
    }
  ]
}
```

### `POST /voices/reload`
Re-scans `/voices` (and `/app/voices`) for newly added or removed models without restarting the container.

**Response (`200 OK`)**:
```json
{
  "status": "reloaded",
  "voices_count": 2,
  "default_voice": "en_US-lessac-low",
  "voices": ["en_US-lessac-low", "my_custom_voice-int8"]
}
```

### `POST /synthesize`
Synthesizes speech and returns `audio/wav` (default) or raw `audio/pcm`.

**Request Body**:
| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `text` | `string` | *(required)* | Input text to synthesize |
| `voice` | `string \| null` | `null` | Voice ID (uses `DEFAULT_VOICE` if omitted) |
| `speaker` | `string \| int \| null` | `null` | Speaker name or numeric ID for multi-speaker voices |
| `length_scale` | `float \| null` | `null` | Duration multiplier (`< 1.0` faster, `> 1.0` slower) |
| `noise_scale` | `float \| null` | `null` | Generator variance |
| `noise_w` | `float \| null` | `null` | Phoneme duration noise |
| `response_format` | `"wav" \| "pcm"` | `"wav"` | Output audio format |

**Example**:
```bash
curl -X POST http://localhost:8000/synthesize \
  -H "Content-Type: application/json" \
  -d '{"text": "Front door unlocked.", "voice": "en_US-lessac-low", "length_scale": 1.0}' \
  --output speech.wav
```

Response headers include `X-Voice-Id`, `X-Sample-Rate`, `X-Sample-Width`, and `X-Channels`.

### `POST /v1/audio/speech`
OpenAI-compatible TTS endpoint.

**Request Body**:
| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `model` | `string` | `"onnx-tts"` | Ignored compatibility field |
| `input` | `string` | *(required)* | Text to synthesize |
| `voice` | `string` | `"default"` | Voice ID or `"default"` |
| `speed` | `float` | `1.0` | Playback speed (`0.25`–`4.0`; mapped to `length_scale = 1.0 / speed`) |
| `response_format` | `"wav" \| "pcm"` | `"wav"` | Supported formats: `wav`, `pcm` |
| `speaker` | `string \| int \| null` | `null` | Optional speaker override |

**Example**:
```bash
curl -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model": "onnx-tts", "input": "Hello world!", "voice": "default", "speed": 1.0}' \
  --output speech.wav
```

---

## 3. CLI Commands

```bash
# Start both Wyoming (:10200) and HTTP (:8000) servers
onnx-tts serve

# List discovered voices (use --json for machine-readable output)
onnx-tts list-voices

# One-shot synthesis to a WAV file
onnx-tts speak --text "Testing ONNX TTS" --voice en_US-lessac-low --out test.wav
```

---

## 4. Voice Metadata Formats

### Piper (`<voice>.onnx` + `<voice>.onnx.json`)
Standard Piper JSON config containing `audio.sample_rate`, `phoneme_type` (`"espeak"` or `"text"`), `espeak.voice`, `phoneme_id_map`, `inference`, and optional `speaker_id_map`.

### Tiny-TTS 4-File Split (`<voice_dir>/`)
Directory containing:
- `text_encoder.onnx`
- `duration_predictor.onnx`
- `flow.onnx`
- `decoder.onnx`
- Optional `tinytts.json` override:
  ```json
  {
    "sample_rate": 44100,
    "language": "EN",
    "add_blank": true,
    "noise_scale": 0.667,
    "length_scale": 1.0,
    "noise_w": 0.8,
    "speaker_id_map": { "default": 0 },
    "description": "Custom Tiny-TTS voice"
  }
  ```
