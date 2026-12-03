FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive \
    MUJOCO_GL=egl \
    PYOPENGL_PLATFORM=egl \
    UV_LINK_MODE=copy

RUN apt-get update && apt-get install -y --no-install-recommends \
    libegl1 \
    libgles2 \
    libgl1 \
    libglib2.0-0 \
    libosmesa6 \
    ca-certificates \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

WORKDIR /workspace
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-install-project

COPY asym_dock ./asym_dock
COPY submission ./submission
COPY scripts ./scripts
COPY starter_bc.py eval.py README.md ./
RUN uv sync --frozen

CMD ["uv", "run", "python", "scripts/bench_env.py"]
