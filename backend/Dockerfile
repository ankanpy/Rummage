# CPU build: works anywhere (Intel/AMD Linux, Apple-silicon Macs via Docker Desktop). Docker on a Mac cannot use the
# Mac's GPU, so on a Mac this is CPU-only and slow for images and video; for the Mac GPU run natively (run-mac.sh in the project root).
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 HF_HOME=/models DATA_DIR=/data

# ffmpeg decodes audio and video (soundtracks to 16 kHz mono, keyframes to pictures).
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*

# CPU-only torch keeps the image far smaller than the default CUDA build.
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY . .
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
