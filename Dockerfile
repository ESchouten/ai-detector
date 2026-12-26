ARG TARGETARCH
# Update these digests deliberately after qualifying the upstream runtime.
ARG ULTRALYTICS_TAG_AMD64=8.4.243@sha256:09bcbac01b9ca0a9d91c22dab76c8fd6b1d60fbe2b877a31343c967d15d023ef

# Multi-platform Node 26 base; update deliberately alongside container smoke checks.
FROM node:26-trixie-slim@sha256:a74d637856659a6f5bb7e8e815a0c9c0be1901711ae0d0279c1e8a53e8d0c27e AS node

FROM node AS web

WORKDIR /app/web

COPY web/package.json web/pnpm-lock.yaml web/pnpm-workspace.yaml ./
RUN npm install --global "$(node -p 'require("./package.json").packageManager')" \
    && pnpm install --frozen-lockfile

COPY web .
COPY config /app/config

# As the desktop build does: name the version, and keep the bundled presets unless this is a release.
ARG REF_NAME=main
RUN case "$REF_NAME" in v[0-9]*) preview=false version="${REF_NAME#v}" ;; *) preview=true version="$REF_NAME" ;; esac \
    && printf "export const version = '%s';\nexport const preview = %s;\n" "$version" "$preview" > src/lib/version.ts

# The build needs more memory than Node allows itself on a host with 8 GB.
RUN pnpm exec svelte-kit sync \
    && NODE_OPTIONS=--max-old-space-size=4096 pnpm build \
    && pnpm prune --prod --ignore-scripts

FROM --platform=linux/amd64 ultralytics/ultralytics:${ULTRALYTICS_TAG_AMD64} AS runtime-amd64

# ARM64 is for Jetson Orin and Thor with JetPack 7.2, which run the standard ARM64 CUDA 13
# software. This follows Ultralytics' recipe for it and leaves out the many gigabytes of
# NVIDIA's general PyTorch image that the detector never loads.
FROM --platform=linux/arm64 ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09 AS runtime-arm64
ENV PIP_BREAK_SYSTEM_PACKAGES=1 PIP_NO_CACHE_DIR=1
RUN apt-get update \
    && apt-get install --yes --no-install-recommends ca-certificates libgl1 libglib2.0-0 python3 python3-pip \
    && rm -rf /var/lib/apt/lists/*
# One layer each: a registry keeps what has arrived, so a download or upload that is cut off
# repeats a few gigabytes at most, and a newer TensorRT replaces only its own layer.
RUN pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
RUN pip install onnx onnxslim \
        https://github.com/ultralytics/assets/releases/download/v0.0.0/onnxruntime_gpu-1.24.0-cp312-cp312-linux_aarch64.whl
# TensorRT from NVIDIA's Jetson packages for JetPack 7.2. The one on PyPI is built for ARM
# servers and refuses to build an engine on an Orin.
ADD --chmod=644 https://repo.download.nvidia.com/jetson/jetson-ota-public.asc /etc/apt/keyrings/jetson.asc
RUN echo "deb [signed-by=/etc/apt/keyrings/jetson.asc] https://repo.download.nvidia.com/jetson/common r39.2 main" \
        > /etc/apt/sources.list.d/jetson.list \
    && apt-get update \
    && apt-get install --yes --no-install-recommends python3-libnvinfer=10.16.2.10-1+cuda13.2 \
    && rm -rf /var/lib/apt/lists/*
# NVIDIA's own base images say this; without it the NVIDIA runtime passes no GPU in.
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility

FROM runtime-${TARGETARCH} AS runtime
ARG TARGETARCH

# Replace the base image's uv, which takes precedence over /bin on PATH.
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /usr/local/bin/

# The web application runs on Node, which may listen on port 80 without being root, also when
# the container shares the host's network. It needs libatomic, which the ARM64 base lacks, and
# OpenCV needs libGL and GLib, which the AMD64 base lacks. Before the sources, so that an
# update of the application does not download these again.
COPY --from=node /usr/local/bin/node /usr/local/bin/node
RUN apt-get update \
    && apt-get install --yes --no-install-recommends libatomic1 libcap2-bin libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && setcap cap_net_bind_service=+ep /usr/local/bin/node

WORKDIR /app/detector

# Lock torch versions to prevent replacement by system packages. As name==version: the ARM64
# base installed them from wheel files that are gone, which a plain freeze would point at.
RUN pip list --format=freeze | grep -E "^(torch|torchvision|torchaudio)==" > constraints.txt

# Install the detector directly into the ultralytics Python environment.
# amd64 images install the project NVIDIA extra explicitly; arm64 images
# keep the ONNX runtime installed with their base above.
# --break-system-packages is needed because Debian marks system Python as externally managed
COPY detector/pyproject.toml ./
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ "$TARGETARCH" = "amd64" ]; then \
        uv pip install --system --break-system-packages --constraint constraints.txt -r pyproject.toml --extra nvidia; \
    else \
        uv pip install --system --break-system-packages --constraint constraints.txt -r pyproject.toml; \
    fi

# Setup a non-root user
RUN groupadd --system --gid 999 nonroot \
    && useradd --system --gid 999 --uid 999 --create-home nonroot

# Give nonroot user write access to ultralytics weights directory (for model downloads)
RUN mkdir -p /ultralytics/weights && chown -R nonroot:nonroot /ultralytics

# Source edits and release tags do not invalidate the dependency layer.
COPY --chown=nonroot:nonroot detector ./
ARG REF_NAME=main
RUN printf 'TYPE = "cuda"\nREF_NAME = "%s"\n' "$REF_NAME" > src/aidetector/version.py \
    && uv pip install --system --break-system-packages --no-deps . \
    # On a Jetson the detector also builds TensorRT engines, before monitoring starts.
    && if [ "$TARGETARCH" = "arm64" ]; then \
        printf '#!/bin/sh\nexec aidetector --prefer-tensorrt "$@"\n' > /app/aidetector && chmod +x /app/aidetector; \
    else \
        ln -s "$(command -v aidetector)" /app/aidetector; \
    fi

# The web application, which starts the detector and keeps it running.
COPY --from=web --chown=nonroot:nonroot /app/web/build /app/build
COPY --from=web --chown=nonroot:nonroot /app/web/package.json /app/web/node-server.mjs /app/
COPY --from=web --chown=nonroot:nonroot /app/web/node_modules /app/node_modules

# The detector's many threads otherwise each keep memory of their own that they no longer use.
ENV MALLOC_ARENA_MAX=2
# Load only used CUDA kernels, cap PyTorch allocator fragmentation on 8 GB Jetsons,
# and stop OpenMP threads from busy-spinning while cameras decode.
ENV CUDA_MODULE_LOADING=LAZY
ENV PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64,garbage_collection_threshold:0.6
ENV OMP_WAIT_POLICY=PASSIVE
ENV NODE_ENV=production
ENV HOST=0.0.0.0
ENV PORT=3000
ENV AIDETECTOR_EXECUTABLE=/app/aidetector

RUN mkdir -p /data && chown nonroot:nonroot /app /data

# Use the non-root user to run our application
USER nonroot
WORKDIR /data

EXPOSE 3000

CMD ["node", "--max-old-space-size=384", "/app/node-server.mjs"]

# Built by the container check only: it runs the image without exporting its gigabytes first.
FROM runtime AS check
RUN --mount=type=bind,source=web/tests/container-smoke.mjs,target=/smoke.mjs node /smoke.mjs

# The image that is published.
FROM runtime
