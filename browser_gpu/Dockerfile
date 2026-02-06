# dockerfile
# Dockerfile for Cloud Run GPU deployment
FROM nvidia/cuda:12.2.2-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# System deps for headless VTK with EGL
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip python3-venv \
    libegl1 libgl1 libglvnd0 libopengl0 libgles2 libgbm1 \
    libx11-6 libxext6 libxrender1 libxi6 libxcb1 \
    libosmesa6 \
    mesa-utils mesa-utils-extra \
    curl \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Python deps first for better layer caching
COPY requirements.txt .
RUN python3 -m pip install --no-cache-dir --upgrade pip && \
    python3 -m pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Headless/EGL config and app defaults
ENV VTK_DEFAULT_OPENGL_WINDOW=egl \
    VTK_DEFAULT_RENDER_WINDOW_OFFSCREEN=1 \
    HEADLESS=1 \
    DATA_DIR=/tmp/data \
    OUT_DIR=/tmp/output \
    PORT=8080 \
    TRAME_DISABLE_BROWSER=1

# Create writable dirs
RUN mkdir -p /tmp/data /tmp/output && chmod -R 777 /tmp

EXPOSE 8080
# Note: Cloud Run ignores Dockerfile HEALTHCHECK

# ✅ Ensure your app binds to 0.0.0.0 and uses $PORT (shell form to expand ${PORT})
CMD bash -lc 'python3 -u app_ui.py --server --host 0.0.0.0 --port ${PORT:-8080}'
