# syntax=docker/dockerfile:1.6
# Standalone image built from a PUBLIC NVIDIA CUDA base, NOT isaaclab:2.3.2.
# Build from the repository ROOT with: bash deployment/local_mjlab/build.sh
ARG CUDA_BASE=nvidia/cuda:12.8.1-devel-ubuntu24.04
FROM ${CUDA_BASE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MIMIC_LITE_LOCAL_ASSETS_ONLY=1 \
    HF_HUB_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    MUJOCO_GL=egl \
    UV_HTTP_TIMEOUT=180 \
    UV_LINK_MODE=copy \
    PATH=/opt/active_adaption/bin:${PATH}

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

RUN apt-get update && apt-get install -y --no-install-recommends \
      python3.12 python3.12-dev python3.12-venv python3-pip \
      git curl ca-certificates build-essential cmake \
      libgl1 libegl1 libgles2 libopengl0 libglib2.0-0 \
      libglfw3 libx11-6 libxext6 libsm6 libgomp1 \
      ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && python3.12 -m venv /opt/active_adaption

WORKDIR /workspace/l0_mimic-lite
COPY . .

RUN chmod +x deployment/local_mjlab/*.sh
RUN --mount=type=cache,target=/root/.cache/uv \
    bash deployment/local_mjlab/install_python.sh

# The project registry is created dynamically by entrypoint, not baked in with
# absolute paths from another machine. A shared workspace is NOT mounted.
RUN install -d -m 1777 /workspace/l0_mimic-lite/.cache \
    && mkdir -p projects/mimic-lite/experiments /workspace/data /workspace/container-home \
    && chmod -R a+rwX /workspace/container-home /workspace/data \
    && chmod +x deployment/local_mjlab/entrypoint.sh

ENTRYPOINT ["/workspace/l0_mimic-lite/deployment/local_mjlab/entrypoint.sh"]
CMD ["bash"]
