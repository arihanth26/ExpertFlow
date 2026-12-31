# syntax=docker/dockerfile:1
# ExpertFlow inference server image (CUDA runtime, non-root).
# Build:  docker build -t expertflow:0.1.0rc1 .
# Run:    docker run --gpus all --init -p 8000:8000 -e EXPERTFLOW_API_KEY=... -v /path/to/models:/models expertflow:0.1.0rc1 \
#           expertflow serve --host 0.0.0.0 --port 8000 --model /models/<checkpoint>   (or -e EXPERTFLOW_MODEL=...)
# See docs/container.md. Model weights are never baked into the image.

ARG CUDA_IMAGE=nvidia/cuda:12.8.1-runtime-ubuntu24.04
FROM ${CUDA_IMAGE}

# PyTorch wheel index matching the CUDA runtime above (cu128 supports Blackwell, Hopper and Ampere GPUs).
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128
ARG TORCH_SPEC=torch

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    HF_HOME=/models/.cache/huggingface

# Distribution packages follow the pinned base image; versions are not pinned individually.
# hadolint ignore=DL3008
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-venv ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# pip and PyTorch versions are chosen by build arguments (TORCH_SPEC, TORCH_INDEX_URL) to match the CUDA base.
# hadolint ignore=DL3013
RUN python3 -m venv "$VIRTUAL_ENV" \
    && pip install --upgrade pip \
    && pip install "$TORCH_SPEC" --index-url "$TORCH_INDEX_URL"

WORKDIR /opt/expertflow
COPY pyproject.toml MANIFEST.in README.md LICENSE NOTICE ./
COPY expertflow ./expertflow
# hadolint ignore=DL3013
RUN pip install ".[server]" && rm -rf /opt/expertflow/build

COPY docker/entrypoint.sh /usr/local/bin/expertflow-entrypoint
RUN chmod 0755 /usr/local/bin/expertflow-entrypoint \
    && useradd --create-home --uid 10001 --shell /usr/sbin/nologin expertflow \
    && mkdir -p /models \
    && chown expertflow:expertflow /models

USER 10001:10001
WORKDIR /home/expertflow
EXPOSE 8000

ENTRYPOINT ["/usr/local/bin/expertflow-entrypoint"]
CMD ["expertflow", "serve", "--host", "0.0.0.0"]
