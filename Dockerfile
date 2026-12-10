FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VOICES_DIR=/voices \
    BUNDLED_VOICES_DIR=/app/voices \
    INCLUDE_BUNDLED_VOICES=true \
    WYOMING_HOST=0.0.0.0 \
    WYOMING_PORT=10200 \
    HTTP_HOST=0.0.0.0 \
    HTTP_PORT=8000

RUN apt-get update && apt-get install -y --no-install-recommends \
    espeak-ng \
    libespeak-ng1 \
    libsndfile1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY scripts/ ./scripts/
COPY voices/ /app/voices/

RUN pip install --no-cache-dir --no-deps . \
    && mkdir -p /voices

VOLUME ["/voices"]

EXPOSE 10200 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

ENTRYPOINT ["onnx-tts"]
CMD ["serve"]
