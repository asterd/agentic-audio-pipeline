# Fully provisioned image with ffmpeg, torch CPU, pyannote, whisper, etc.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg build-essential git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps
COPY requirements.txt .
# Use PyTorch CPU index
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.6.0+cpu torchaudio==2.6.0
RUN pip install --no-cache-dir -r requirements.txt

# Copy app code (can be overridden with volume mount for development)
COPY app ./app

# Optional: pre-download Whisper model at build-time (small) to avoid cold start
RUN python - <<'PY'
import whisper
whisper.load_model('small')
PY

# Optional: pre-download pyannote pipeline if token is provided at build time
# Pass --build-arg HF_TOKEN=hf_xxx to docker build to enable
ARG HF_TOKEN=""
ENV HUGGINGFACE_TOKEN=$HF_TOKEN
RUN if [ -n "$HUGGINGFACE_TOKEN" ]; then \
        python -c "from pyannote.audio import Pipeline; import os; m=os.environ.get('PYANNOTE_MODEL','pyannote/speaker-diarization-3.1'); pipe=Pipeline.from_pretrained(m, use_auth_token=os.environ.get('HUGGINGFACE_TOKEN')); print('Pyannote pipeline ready:', pipe)"; \
    fi

# Expose and volumes
EXPOSE 8000
VOLUME ["/data", "/config", "/app"]

# Default env (overridden by /config/.env)
ENV OUTPUT_DIR="/data/output"
ENV PYANNOTE_MODEL="pyannote/speaker-diarization-3.1"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
