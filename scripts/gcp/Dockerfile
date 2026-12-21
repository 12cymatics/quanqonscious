FROM nvidia/cuda:12.8.1-devel-ubuntu24.04@sha256:4b9ed5fa8361736996499f64ecebf25d4ec37ff56e4d11323ccde10aa36e0c43

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    build-essential ca-certificates curl git python3-pip python3-venv xz-utils \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m pip install --target=/usr/local/lib/python3.12/dist-packages \
    --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0 \
    && python3 -m pip install --target=/opt/uploader google-cloud-storage==3.18.2

WORKDIR /opt/faraday
COPY dns/ dns/
COPY faraday/ faraday/
COPY scripts/ scripts/
COPY vedic_book.py REVISION ./
COPY scripts/gcp/worker.py /opt/uploader/worker.py
RUN bash scripts/colab_run_real_hybrid_gpu.sh --prepare-l4-image
ENTRYPOINT ["/usr/bin/python3", "/opt/uploader/worker.py"]
