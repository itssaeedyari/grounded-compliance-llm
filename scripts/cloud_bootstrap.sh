#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Provision a fresh Ubuntu 22.04/24.04 GPU server for training: hardware preflight, system packages, the Python
# environments, llama.cpp, Hugging Face login and the base model download. Safe to re-run: finished steps are skipped.
#
#   HF_TOKEN=hf_... ./scripts/cloud_bootstrap.sh
#
# Optional environment:
#   HTTPS_PROXY / HF_ENDPOINT / UV_DEFAULT_INDEX  proxy, Hugging Face mirror, PyPI mirror for throttled networks
#   MIN_VRAM_GB (80)  MIN_DISK_GB (120)  BASE_MODEL  LLAMA_CPP_DIR (/opt/llama.cpp)  LLAMA_CPP_REF  VLLM_VERSION
#   SKIP_APT=1  skip apt-get when the image already has the packages or you have no sudo
set -euo pipefail
cd "$(dirname "$0")/.."

MIN_VRAM_GB=${MIN_VRAM_GB:-80}
MIN_DISK_GB=${MIN_DISK_GB:-120}   # the pipeline needs about 90 GB for a 7B model; 200 GB disks have ~185 GB free
LLAMA_CPP_DIR=${LLAMA_CPP_DIR:-/opt/llama.cpp}
LLAMA_CPP_REF=${LLAMA_CPP_REF:-master}   # shortcut: unpinned; pin a release tag (bNNNN) once one is verified here
VLLM_VERSION=${VLLM_VERSION:-0.34.0}
BASE_MODEL=${BASE_MODEL:-$(sed -n 's/^base_model: *\([^ #]*\).*/\1/p' configs/lora_bf16.yaml)}
SUDO=$([[ $EUID -eq 0 ]] && echo "" || echo sudo)
export UV_HTTP_TIMEOUT=300 PATH="$HOME/.local/bin:$PATH"

log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
retry() {  # flaky networks: 5 tries with growing pauses
  local n=1
  until "$@"; do
    (( n >= 5 )) && { log "failed after 5 tries: $*"; return 1; }
    log "try $n failed, retrying: $*"; sleep $(( n * 15 )); n=$(( n + 1 ))
  done
}

log "1/5 hardware preflight"
command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found: the NVIDIA driver is missing" >&2; exit 1; }
vram_gb=$(( $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1) / 1024 ))
disk_gb=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
ram_gb=$(( $(awk '/MemTotal/ {print $2}' /proc/meminfo) / 1024 / 1024 ))
log "GPU $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1): ${vram_gb} GB VRAM, ${disk_gb} GB free disk, ${ram_gb} GB RAM"
(( vram_gb >= MIN_VRAM_GB )) || { echo "need at least ${MIN_VRAM_GB} GB VRAM (set MIN_VRAM_GB to override)" >&2; exit 1; }
(( disk_gb >= MIN_DISK_GB )) || { echo "need at least ${MIN_DISK_GB} GB free disk (set MIN_DISK_GB to override)" >&2; exit 1; }
(( ram_gb >= 32 )) || log "warning: ${ram_gb} GB RAM; 32 GB or more is recommended for merging and AWQ"

log "2/5 system packages"
if [[ "${SKIP_APT:-0}" != 1 ]]; then
  retry $SUDO apt-get -o Acquire::Retries=5 update -q
  retry $SUDO env DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=5 install -y -q \
    git tmux htop nvtop build-essential cmake zstd pv curl ca-certificates
fi

log "3/5 Python environments"
command -v uv >/dev/null || retry sh -c 'curl -LsSf https://astral.sh/uv/install.sh | sh'
# --inexact keeps flash-attn and gguf-py, installed below and not in uv.lock, when the bootstrap runs again.
retry uv sync --locked --inexact --python 3.12 --extra train --extra quant --extra serve --extra dev
if ! .venv/bin/python -c "import flash_attn" 2>/dev/null; then
  uv pip install --python .venv/bin/python setuptools wheel packaging ninja psutil
  MAX_JOBS=$(nproc) retry uv pip install --python .venv/bin/python --no-build-isolation flash-attn \
    || log "warning: flash-attn did not install; training falls back to PyTorch SDPA attention"
fi
# vLLM pins its own torch, so it gets its own environment. The pipeline uses it only to serve models for evaluation.
if [[ ! -x .venv-vllm/bin/vllm ]]; then
  uv venv --python 3.12 .venv-vllm
  retry uv pip install --python .venv-vllm/bin/python "vllm==${VLLM_VERSION}"
fi

log "4/5 llama.cpp (GGUF conversion, quantization and serving)"
if [[ ! -x "$LLAMA_CPP_DIR/build/bin/llama-quantize" || ! -x "$LLAMA_CPP_DIR/build/bin/llama-server" ]]; then
  $SUDO mkdir -p "$LLAMA_CPP_DIR" && $SUDO chown "$(id -u):$(id -g)" "$LLAMA_CPP_DIR"
  [[ -d "$LLAMA_CPP_DIR/.git" ]] || retry git clone --depth 1 --branch "$LLAMA_CPP_REF" \
    https://github.com/ggml-org/llama.cpp "$LLAMA_CPP_DIR"
  cuda=OFF
  { command -v nvcc >/dev/null || [[ -x /usr/local/cuda/bin/nvcc ]]; } && cuda=ON
  [[ $cuda == OFF ]] && log "warning: nvcc not found; llama-server will evaluate GGUF files on CPU (slow)"
  PATH="/usr/local/cuda/bin:$PATH" cmake -S "$LLAMA_CPP_DIR" -B "$LLAMA_CPP_DIR/build" -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=$cuda -DLLAMA_CURL=OFF
  cmake --build "$LLAMA_CPP_DIR/build" -j"$(nproc)" --target llama-quantize llama-server
fi
# convert_hf_to_gguf.py needs the gguf package from the same checkout.
uv pip install --python .venv/bin/python -e "$LLAMA_CPP_DIR/gguf-py" sentencepiece protobuf

log "5/5 Hugging Face"
if [[ -n "${HF_TOKEN:-}" ]]; then
  .venv/bin/hf auth whoami
else
  log "HF_TOKEN is not set: downloads still work (the base model is ungated), --push-to-hub will not"
fi
# The Mistral repos ship the weights twice (HF shards and consolidated.safetensors): fetch only the HF shards.
retry .venv/bin/hf download "$BASE_MODEL" --exclude "consolidated.safetensors" "original/*"
log "bootstrap finished: next, ./scripts/run_training_pipeline.sh --smoke inside tmux, then the full run"
