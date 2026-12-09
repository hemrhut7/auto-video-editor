# Cloud Run Jobs container for auto-video-editor (deploy in asia-northeast1)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    fonts-noto-cjk \
    libgl1 \
    libglib2.0-0 \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY src/ ./src/
COPY assets/music/ ./assets/music/

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir ".[cloud]"

ENTRYPOINT ["python", "-m", "auto_video_editor.cloud_run"]
