#FROM rayproject/ray:2.54.0
FROM python:3.11

# Install PyTorch for NVIDIA CUDA, not ROCm
RUN pip install --no-cache-dir \
    torch \
    torchvision \
    torchaudio \
    --index-url https://download.pytorch.org/whl/cu124

RUN pip install --no-cache-dir lightning requests "ray[serve]"

COPY serve.py /app/
WORKDIR /app

EXPOSE 8000 8265 10001
CMD ["bash", "-lc", "\
ray start --head --dashboard-host=0.0.0.0 --dashboard-port=8265 --ray-client-server-port=10001 --disable-usage-stats && \
serve start --http-host 0.0.0.0 --http-port 8000 && \
serve run serve:app --non-blocking && \
tail -f /dev/null"]
