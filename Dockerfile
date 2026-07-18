FROM nvidia/cuda:12.2.2-runtime-ubuntu22.04

RUN apt-get update -y && DEBIAN_FRONTEND=noninteractive apt-get install -y \
    # Install python 3.10 (Note: default in an Ubuntu 22.04 image), and other tools if needed
    python3 python3-pip python3-venv wget \
    # Install audio dependencies if needed:
    ffmpeg libsndfile-dev \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# Turn off buffering for easier container logging
ENV PYTHONUNBUFFERED 1

# Install the project's Python dependencies with pip (hatchling build backend, no Poetry).
WORKDIR /workspace
COPY pyproject.toml README.md LICENSE ./
COPY skey_infer ./skey_infer
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install -U pip \
    && /opt/venv/bin/pip install .
ENV PATH="/opt/venv/bin:${PATH}"

CMD ["skey-infer", "--help"]
