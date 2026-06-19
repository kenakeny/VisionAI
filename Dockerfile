FROM python:3.11-slim

# System libs required by OpenCV headless + ultralytics
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libsm6 \
    libxrender1 \
    libxext6 \
    libgl1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first — this layer is cached until requirements.txt changes
COPY requirements-api.txt .
# PyTorch CPU-only build lives on a separate index
RUN pip install --no-cache-dir \
      --extra-index-url https://download.pytorch.org/whl/cpu \
      -r requirements-api.txt

# Copy application code (models are NOT included — mounted via docker-compose volume)
COPY api/ ./api/
COPY static/ ./static/
COPY app.py .
COPY stats/ ./stats/

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
