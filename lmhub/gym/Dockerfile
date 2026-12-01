# Hardened multi-stage runtime for LM Hub Signed Research Gym.
# Operators deploying shared runners should pin base images to immutable @sha256 digests.
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONNOUSERSITE=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    HOME=/tmp \
    TMPDIR=/tmp

RUN groupadd --gid 65532 lmhub && \
    useradd --uid 65532 --gid 65532 --no-create-home --shell /usr/sbin/nologin lmhub && \
    mkdir -p /opt/lmhub /workspace /workspace/plugin && \
    chown -R 65532:65532 /workspace

WORKDIR /opt/lmhub
COPY pyproject.toml README.md /opt/lmhub/
COPY lmhub /opt/lmhub/lmhub
COPY configs /opt/lmhub/configs

RUN python -m pip install --no-cache-dir --upgrade pip && \
    python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.5.0" && \
    python -m pip install --no-cache-dir . && \
    chmod -R a+rX /opt/lmhub

FROM base AS worker
USER 65532:65532
WORKDIR /workspace
ENTRYPOINT ["python3", "-m", "lmhub"]
CMD ["doctor"]

FROM base AS verifier
USER 65532:65532
WORKDIR /workspace
ENTRYPOINT ["python3", "-m", "lmhub"]
CMD ["gym-demo"]
