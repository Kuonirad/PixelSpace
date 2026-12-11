FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "runpod==1.8.1" "cupy-cuda12x==14.0.1" "cuda-toolkit[cudart,nvrtc]==12.9.1" "numpy>=2,<2.6" "Pillow>=10.4,<14"
WORKDIR /worker
COPY webhook.py .
CMD ["python", "-u", "webhook.py"]
