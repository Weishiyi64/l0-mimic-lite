# mjlab + mimic-lite image, layered on the cluster Isaac Lab 2.3.2 tarball.
# Base tag after `docker load -i /data/home/zsj/images/isaaclab-2.3.2.tar`:
#   127.0.0.1:5000/nvidia/isaac-lab:2.3.2  (also tagged isaaclab:2.3.2)
FROM isaaclab:2.3.2

ENV ACCEPT_EULA=Y \
    PRIVACY_CONSENT=Y \
    DEBIAN_FRONTEND=noninteractive \
    UV_PYTHON=3.12 \
    UV_PROJECT_ENVIRONMENT=/opt/mjlab-env \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_HTTP_TIMEOUT=120 \
    HF_HUB_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    PYTHONUNBUFFERED=1 \
    WORKSPACE=/workspace/l0_mimic-lite \
    PATH=/opt/mjlab-env/bin:/usr/local/bin:/usr/bin:/bin

SHELL ["/bin/bash", "-c"]

RUN set -eux; \
    if [ -f /etc/apt/sources.list ]; then \
      sed -i \
        -e 's|http://archive.ubuntu.com/ubuntu|http://mirrors.aliyun.com/ubuntu|g' \
        -e 's|https://archive.ubuntu.com/ubuntu|http://mirrors.aliyun.com/ubuntu|g' \
        -e 's|http://security.ubuntu.com/ubuntu|http://mirrors.aliyun.com/ubuntu|g' \
        -e 's|https://security.ubuntu.com/ubuntu|http://mirrors.aliyun.com/ubuntu|g' \
        /etc/apt/sources.list; \
    fi; \
    if ls /etc/apt/sources.list.d/*.sources >/dev/null 2>&1; then \
      sed -i \
        -e 's|http://archive.ubuntu.com/ubuntu|http://mirrors.aliyun.com/ubuntu|g' \
        -e 's|https://archive.ubuntu.com/ubuntu|http://mirrors.aliyun.com/ubuntu|g' \
        -e 's|http://security.ubuntu.com/ubuntu|http://mirrors.aliyun.com/ubuntu|g' \
        -e 's|https://security.ubuntu.com/ubuntu|http://mirrors.aliyun.com/ubuntu|g' \
        /etc/apt/sources.list.d/*.sources; \
    fi; \
    printf '%s\n' \
      'Acquire::http::Timeout "20";' \
      'Acquire::https::Timeout "20";' \
      'Acquire::Retries "5";' \
      > /etc/apt/apt.conf.d/99timeout; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
        python3.12 \
        python3.12-venv \
        python3.12-dev \
        python3-pip \
        git \
        curl \
        ca-certificates \
        build-essential \
        libgl1 \
        libglib2.0-0 \
        libgomp1; \
    rm -rf /var/lib/apt/lists/*; \
    python3.12 -m pip install --break-system-packages --no-cache-dir uv; \
    ln -sf /usr/bin/python3.12 /usr/local/bin/python3; \
    printf '%s\n' 'export PATH=/opt/mjlab-env/bin:$PATH' 'unalias python 2>/dev/null || true' 'unalias python3 2>/dev/null || true' > /etc/profile.d/mjlab.sh; \
    sed -i '/alias python/d' /root/.bashrc /root/.profile 2>/dev/null || true

COPY docker/mjlab/vendor/mjhub /opt/vendor/mjhub
COPY docker/mjlab/vendor/any4hdmi /opt/vendor/any4hdmi
COPY . /workspace/l0_mimic-lite
COPY docker/mjlab/pyproject.toml /workspace/l0_mimic-lite/venv/mjlab/pyproject.toml
COPY docker/mjlab/entrypoint.sh /opt/mjlab/entrypoint.sh

RUN chmod +x /opt/mjlab/entrypoint.sh \
    && python3.12 - <<'PY'
from pathlib import Path

GIT_MJHUB = '"mjhub @ git+https://github.com/EGalahad/mjhub.git@main"'
GIT_ANY4HDMI = '"any4hdmi @ git+https://github.com/EGalahad/any4hdmi.git@main"'
SOURCES = """

[tool.uv.sources]
mjhub = { path = "/opt/vendor/mjhub" }
any4hdmi = { path = "/opt/vendor/any4hdmi" }
"""

def patch(path: Path) -> None:
    text = path.read_text().replace(GIT_MJHUB, '"mjhub"').replace(GIT_ANY4HDMI, '"any4hdmi"')
    if "[tool.uv.sources]" not in text:
        text = text.rstrip() + SOURCES
    path.write_text(text)
    print("patched", path)

patch(Path("/workspace/l0_mimic-lite/projects/mimic-lite/pyproject.toml"))
patch(Path("/opt/vendor/any4hdmi/pyproject.toml"))
print("mjhub exists", Path("/opt/vendor/mjhub/pyproject.toml").exists())
print("any4hdmi exists", Path("/opt/vendor/any4hdmi/pyproject.toml").exists())
PY

WORKDIR /workspace/l0_mimic-lite

RUN --mount=type=cache,target=/root/.cache/uv \
    uv --project /workspace/l0_mimic-lite/venv/mjlab sync

RUN /opt/mjlab-env/bin/aa-discover-projects; \
    /opt/mjlab-env/bin/python -c "\
from pathlib import Path; \
import json; \
p=Path('/workspace/l0_mimic-lite/.cache/projects.json'); \
data=json.loads(p.read_text()); \
\
[info.__setitem__('enabled', True) for cat in data.values() for name, info in cat.items() if name=='mimic_lite']; \
p.write_text(json.dumps(data, indent=2)+'\n'); \
print(p.read_text())"

RUN /opt/mjlab-env/bin/python -c "import mjlab, mujoco, torch, warp; print('mjlab_ok', getattr(mjlab,'__version__','?')); print('mujoco', mujoco.__version__); print('torch', torch.__version__); print('warp', getattr(warp,'__version__','?'))"

ENV MIMIC_LITE_LOCAL_ASSETS_ONLY=1

ENTRYPOINT ["/opt/mjlab/entrypoint.sh"]
CMD ["bash"]
