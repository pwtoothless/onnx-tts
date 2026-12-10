# Bundled Voices

This directory contains the pre-trained offline test voice committed directly into the repository:

- **`en_US-lessac-low.onnx`** + **`en_US-lessac-low.onnx.json`**
  - Source: [`rhasspy/piper-voices`](https://huggingface.co/rhasspy/piper-voices/tree/main/en/en_US/lessac/low) (LJSpeech / Lessac low-quality US English model, MIT license)
  - Sample rate: `16000` Hz (mono 16-bit PCM)
  - Size: ~63 MB (can be quantized to ~18.7 MB using `python scripts/quantize_onnx.py -i voices/en_US-lessac-low.onnx`)

## Adding Your Own Voices

When running via Docker (`docker compose up`), mount your own voices folder to `/voices` (e.g. `./custom_voices:/voices`):

1. **Piper single-file format**: place both `<voice_name>.onnx` and `<voice_name>.onnx.json` in `/voices` (or any subdirectory).
2. **Tiny-TTS 4-file split format**: place a subfolder (e.g. `/voices/my_tiny_voice/`) containing:
   - `text_encoder.onnx`
   - `duration_predictor.onnx`
   - `flow.onnx`
   - `decoder.onnx`
   - Optional `tinytts.json` override

User voices mounted in `/voices` take precedence over `/app/voices` if a voice ID matches.
