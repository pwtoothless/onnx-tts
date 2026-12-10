# Custom Voice Training Guide (WSL2 / Linux GPU)

This guide walks through training your own custom voice locally on **WSL2 (Ubuntu 22.04/24.04)** or native **Linux** with an **8 GB VRAM NVIDIA GPU** (e.g., RTX 3060 Ti) and **24 GB system RAM**, exporting it to ONNX, optionally quantizing it to **INT8** (~70% smaller), and running it in `onnx-tts`.

- **Recommended path**: Fine-tune **Piper** (`OHF-Voice/piper1-gpl`) from an existing checkpoint. With 15–30 minutes of clean speech, fine-tuning converges in ~2–4 hours on an RTX 3060 Ti.
- **Alternative path**: See [Appendix: Training & Split-Exporting Tiny-TTS](#appendix-training--split-exporting-tiny-tts) for 44.1 kHz 4-file split models.

---

## 1. WSL2 + CUDA Environment Setup

1. Ensure Windows has the latest NVIDIA Game Ready or Studio GPU driver installed (do **not** install a separate Linux GPU driver inside WSL2).
2. Open **Ubuntu** in WSL2 and verify GPU visibility:
   ```bash
   nvidia-smi
   ```
3. Install system dependencies:
   ```bash
   sudo apt-get update
   sudo apt-get install -y \
     python3.11 python3.11-venv python3-pip \
     git ffmpeg espeak-ng libespeak-ng1 libsndfile1 build-essential
   ```
4. Create a training workspace and virtual environment:
   ```bash
   mkdir -p ~/voice-training && cd ~/voice-training
   python3.11 -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip wheel
   ```
5. Install PyTorch with CUDA support (verify the matching CUDA wheel at pytorch.org):
   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
   python -c "import torch; print('CUDA available:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```
6. Clone and install **`piper1-gpl`**:
   ```bash
   git clone https://github.com/OHF-Voice/piper1-gpl.git
   cd piper1-gpl
   pip install -e ".[train]"
   ```

---

## 2. Recording & Dataset Preparation

### Audio Guidelines
- **Length**: 15–30 minutes minimum for fine-tuning (200–500 clips); 1+ hours for higher stability.
- **Clip duration**: 2–10 seconds per `.wav` file, ideally split at natural sentence pauses.
- **Environment**: Quiet room, consistent mic distance, minimal reverb, no background music/fans, no clipping.
- **Transcripts**: Pipe-delimited `metadata.csv` (LJSpeech format, no header):
  ```text
  utt_0001|Hello, welcome to the smart home assistant.
  utt_0002|The living room lights have been turned on.
  ```
  Spell out numbers and abbreviations in spoken form (`twenty three` instead of `23`, `doctor` instead of `Dr.`).

### Resample & Validate with `scripts/prepare_dataset.py`
From this repository, run `scripts/prepare_dataset.py` to convert raw recordings (`.wav`, `.mp3`, `.flac`, `.m4a`) into mono 16-bit PCM WAVs at `22050` Hz (or `16000` Hz if fine-tuning a `low`-quality checkpoint), trim leading/trailing silence, and validate clip durations:

```bash
python /path/to/onnx-tts/scripts/prepare_dataset.py \
  --raw-dir ~/voice-training/raw_audio \
  --metadata ~/voice-training/raw_metadata.csv \
  --output-dir ~/voice-training/dataset \
  --sample-rate 22050
```

> **Important**: Match `--sample-rate` to your base checkpoint (`22050` for `medium`/`high` Piper checkpoints, `16000` for `low` checkpoints like `en_US-lessac-low`).

---

## 3. Fine-Tuning Piper (`piper1-gpl`) on 8 GB VRAM

Training from scratch takes days; **fine-tuning** from a pre-trained Piper checkpoint produces clear speech in a few hours.

### 3.1 Download a Base Checkpoint
Browse checkpoints on Hugging Face ([`rhasspy/piper-checkpoints`](https://huggingface.co/datasets/rhasspy/piper-checkpoints/tree/main)):
```bash
mkdir -p ~/voice-training/base_ckpt
# Example: en_US lessac medium (22050 Hz)
wget -O ~/voice-training/base_ckpt/epoch=2164-step=1355540.ckpt \
  "https://huggingface.co/datasets/rhasspy/piper-checkpoints/resolve/main/en/en_US/lessac/medium/epoch%3D2164-step%3D1355540.ckpt"
```

### 3.2 Preprocess & Train
Run `piper.train` (adjust paths for your system):

```bash
cd ~/voice-training/piper1-gpl

python -m piper.train fit \
  --data.voice_name "my_custom_voice" \
  --data.csv_path ~/voice-training/dataset/metadata.csv \
  --data.audio_dir ~/voice-training/dataset/wavs \
  --model.sample_rate 22050 \
  --data.espeak_voice "en-us" \
  --data.cache_dir ~/voice-training/cache \
  --data.config_path ~/voice-training/my_custom_voice.onnx.json \
  --data.batch_size 16 \
  --trainer.accelerator gpu \
  --trainer.devices 1 \
  --trainer.precision 16-mixed \
  --trainer.max_epochs 3000 \
  --ckpt_path ~/voice-training/base_ckpt/epoch=2164-step=1355540.ckpt
```

#### Memory-Tuning Tips for 8 GB VRAM / 24 GB RAM
- Keep `--data.batch_size 16` (drop to `8` or `12` if you hit `CUDA out of memory`).
- Keep `--trainer.precision 16-mixed` to cut VRAM usage nearly in half on RTX 3060 Ti Tensor Cores.
- If WSL2 RAM spikes during preprocessing/caching, pass `--data.num_workers 2` (or `4`).
- Monitor loss and audio samples with TensorBoard:
  ```bash
  tensorboard --logdir ~/voice-training/piper1-gpl/lightning_logs
  ```
- Stop training (`Ctrl+C`) once validation mel loss plateaus and generated samples sound natural (typically 200–500 additional epochs when fine-tuning).

---

## 4. Export to ONNX & INT8 Quantization

### 4.1 Export `.onnx`
Find your best `.ckpt` under `lightning_logs/version_*/checkpoints/` and export it:

```bash
python -m piper.train.export_onnx \
  --checkpoint ~/voice-training/piper1-gpl/lightning_logs/version_0/checkpoints/last.ckpt \
  --output-file ~/voice-training/my_custom_voice.onnx
```

You now have:
- `my_custom_voice.onnx` (~63 MB FP32)
- `my_custom_voice.onnx.json`

### 4.2 Quantize to INT8 (Optional, ~65–70% Size Savings)
To shrink the model from ~63 MB down to **~18–20 MB** and lower container RAM/CPU cache footprint:

```bash
python /path/to/onnx-tts/scripts/quantize_onnx.py \
  --input ~/voice-training/my_custom_voice.onnx \
  --output ~/voice-training/my_custom_voice-int8.onnx \
  --weight-type qint8 \
  --verify
```

`quantize_onnx.py` automatically copies `my_custom_voice.onnx.json` to `my_custom_voice-int8.onnx.json` and runs an inference verification pass (`--verify`).

---

## 5. Deploy Your Custom Voice into `onnx-tts`

1. Copy your `.onnx` + `.onnx.json` pair into your host's `custom_voices/` folder:
   ```bash
   mkdir -p /path/to/onnx-tts/custom_voices
   cp ~/voice-training/my_custom_voice-int8.onnx* /path/to/onnx-tts/custom_voices/
   ```
2. If the container is already running, reload voices without restarting:
   ```bash
   curl -X POST http://localhost:8000/voices/reload
   ```
3. Or set `DEFAULT_VOICE=my_custom_voice-int8` in `docker-compose.yml` and run `docker compose up -d`.
4. Test synthesis:
   ```bash
   curl -X POST http://localhost:8000/synthesize \
     -H "Content-Type: application/json" \
     -d '{"text": "Hello! My custom voice is now running on CPU.", "voice": "my_custom_voice-int8"}' \
     --output test_custom.wav
   ```

---

## Appendix: Training & Split-Exporting Tiny-TTS

If you prefer the ultra-lightweight 44.1 kHz **Tiny-TTS** (`SynthesizerTrn`) architecture ([`tronghieuit/tiny-tts`](https://github.com/tronghieuit/tiny-tts) / [`pschatzmann/TinyTTS`](https://github.com/pschatzmann/TinyTTS)):

1. Prepare audio at **44,100 Hz** instead of 22,050 Hz:
   ```bash
   python scripts/prepare_dataset.py \
     --raw-dir ~/tiny-training/raw_audio \
     --metadata ~/tiny-training/raw_metadata.csv \
     --output-dir ~/tiny-training/dataset \
     --sample-rate 44100
   ```
2. Train your `SynthesizerTrn` checkpoint (`G_*.pth`) following the upstream `tronghieuit/tiny-tts` training instructions.
3. Export the trained checkpoint into the 4 split ONNX modules expected by `TinyTtsSplitEngine` using `scripts/export_tinytts_split.py`:
   ```bash
   python scripts/export_tinytts_split.py \
     --checkpoint ~/tiny-training/logs/G_150000.pth \
     --tinytts-repo ~/tiny-training/tiny-tts \
     --output-dir ./custom_voices/my_tiny_voice
   ```
   This creates:
   - `custom_voices/my_tiny_voice/text_encoder.onnx`
   - `custom_voices/my_tiny_voice/duration_predictor.onnx`
   - `custom_voices/my_tiny_voice/flow.onnx`
   - `custom_voices/my_tiny_voice/decoder.onnx`
   - `custom_voices/my_tiny_voice/tinytts.json`
4. Optionally quantize all 4 files to INT8 in one command:
   ```bash
   python scripts/quantize_onnx.py \
     --input ./custom_voices/my_tiny_voice \
     --mode tiny_tts \
     --verify
   ```
5. Reload or start the container—`VoiceRegistry` automatically discovers the 4-file directory and advertises it to both Wyoming (`:10200`) and HTTP (`:8000`).
