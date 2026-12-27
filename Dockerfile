ARG TARGETARCH
# Update these digests deliberately after qualifying the upstream runtime.
ARG ULTRALYTICS_TAG_AMD64=8.4.263@sha256:d06a0fc460638dc35a010b4d4a69f9259eaa2f0bd567c4508cc1b8e2f21b7c40

# The app for the browser, which the server serves. It is the same on every platform, so it is
# built once, on the building machine's own.
FROM --platform=$BUILDPLATFORM eclipse-temurin:21-jdk-noble@sha256:94b1944cddd1829ecf6adec6f7b0dd9eb8727320d91309cf053ee9429baf5630 AS app

# The Node that Kotlin builds the browser app with needs libatomic, which this image lacks.
RUN apt-get update \
    && apt-get install --yes --no-install-recommends libatomic1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app/app
COPY app .
RUN ./gradlew --no-daemon --console=plain :composeApp:wasmJsBrowserDistribution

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

# The server runs on a copy of Python that may listen on port 80 without being root, also when
# the container shares the host's network. The detector does not: Linux hides settings such as
# LD_LIBRARY_PATH from a program with a right like that. OpenCV needs libGL and GLib, which the
# AMD64 base lacks. Before the sources, so that an update of the application does not download
# these again.
RUN apt-get update \
    && apt-get install --yes --no-install-recommends libcap2-bin libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && python="$(readlink -f "$(command -v python3)")" \
    && cp "$python" "$python-server" \
    && setcap cap_net_bind_service=+ep "$python-server" \
    && ln -s "$python-server" /usr/local/bin/python3-server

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
        uv pip install --system --break-system-packages --constraint constraints.txt -r pyproject.toml --extra nvidia --extra server; \
    else \
        uv pip install --system --break-system-packages --constraint constraints.txt -r pyproject.toml --extra server; \
    fi

# Setup a non-root user
RUN groupadd --system --gid 999 nonroot \
    && useradd --system --gid 999 --uid 999 --create-home nonroot

# Give nonroot user write access to ultralytics weights directory (for model downloads)
RUN mkdir -p /ultralytics/weights && chown -R nonroot:nonroot /ultralytics

# Source edits and release tags do not invalidate the dependency layer.
COPY --chown=nonroot:nonroot detector ./
ARG REF_NAME=main
# A preview keeps the presets it was built with.
ARG CHANNEL=stable
RUN preview=False && if [ "$CHANNEL" = preview ]; then preview=True; fi \
    && printf 'TYPE = "cuda"\nREF_NAME = "%s"\nPREVIEW = %s\n' "$REF_NAME" "$preview" > src/aidetector/version.py \
    && uv pip install --system --break-system-packages --no-deps . \
    # On a Jetson the detector also builds TensorRT engines, before monitoring starts.
    && if [ "$TARGETARCH" = "arm64" ]; then options='--prefer-tensorrt '; fi \
    # Its many threads otherwise each keep memory of their own that they no longer use. Set
    # here, as the C library takes this from a program that may listen on port 80, like the server.
    && printf '#!/bin/sh\nexec env MALLOC_ARENA_MAX=2 aidetector %s"$@"\n' "${options:-}" > /app/aidetector \
    # The server, which serves the app and starts the detector and keeps it running.
    && printf '#!/bin/sh\nexec python3-server -m aidetector --serve --port "$PORT" "$@"\n' > /app/server \
    && chmod +x /app/aidetector /app/server

COPY --from=app --chown=nonroot:nonroot /app/app/composeApp/build/dist/wasmJs/productionExecutable /app/app-web
COPY --chown=nonroot:nonroot config /app/config

# Cap PyTorch allocator fragmentation on 8 GB Jetsons.
ENV PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64
# PORT as the container has always read it; the Compose example sets 80.
ENV PORT=3000
ENV AIDETECTOR_EXECUTABLE=/app/aidetector
ENV AIDETECTOR_APP=/app/app-web AIDETECTOR_BUNDLED_PRESETS=/app/config

RUN mkdir -p /data && chown nonroot:nonroot /app /data

# Use the non-root user to run our application
USER nonroot
WORKDIR /data

EXPOSE 3000

CMD ["/app/server"]

# Built by the container check only: it runs the image without exporting its gigabytes first.
FROM runtime AS check
RUN --mount=type=bind,source=distribution/smoke.py,target=/smoke.py \
    "$(python3 -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")" -version \
    && python3 /smoke.py python3-server -m aidetector --serve --attached

# The image that is published.
FROM runtime
