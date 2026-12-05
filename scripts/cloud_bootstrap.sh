#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Set up an Ubuntu 22.04/24.04 GPU server for training: the NVIDIA driver, system packages, the CUDA toolkit, the
# Python environments, llama.cpp and the base model. Each step checks what is already there and installs only what is
# missing, so the script is safe to run again. When it has to install the driver it stops: reboot and run it again.
#
#   ./scripts/cloud_bootstrap.sh
#
# Optional environment:
#   HTTPS_PROXY / HF_ENDPOINT / UV_DEFAULT_INDEX  proxy (apt uses it too), Hugging Face mirror, PyPI mirror for
#                                                  throttled or blocked networks
#   MIN_VRAM_GB (80)  MIN_DISK_GB (120)  BASE_MODEL  LLAMA_CPP_DIR (/opt/llama.cpp)  LLAMA_CPP_REF  VLLM_VERSION
#   NVIDIA_DRIVER (580)  driver branch installed when there is none: Ubuntu's nvidia-driver-580-server
#   CUDA_TOOLKIT (13-0)  toolkit installed when there is no nvcc: NVIDIA's apt package cuda-toolkit-13-0
set -euo pipefail
cd "$(dirname "$0")/.."

MIN_VRAM_GB=${MIN_VRAM_GB:-80}
MIN_DISK_GB=${MIN_DISK_GB:-120}   # the pipeline needs about 90 GB for a 7B model; 200 GB disks have ~185 GB free
LLAMA_CPP_DIR=${LLAMA_CPP_DIR:-/opt/llama.cpp}
LLAMA_CPP_REF=${LLAMA_CPP_REF:-master}   # shortcut: unpinned; pin a release tag (bNNNN) once one is verified here
VLLM_VERSION=${VLLM_VERSION:-0.34.0}
NVIDIA_DRIVER=${NVIDIA_DRIVER:-580}      # CUDA 13, which the PyTorch build in uv.lock uses, needs driver 580 or newer
CUDA_TOOLKIT=${CUDA_TOOLKIT:-13-0}
BASE_MODEL=${BASE_MODEL:-$(sed -n 's/^base_model: *\([^ #]*\).*/\1/p' configs/lora_bf16.yaml)}
SUDO=$([[ $EUID -eq 0 ]] && echo "" || echo sudo)
export UV_HTTP_TIMEOUT=300 PATH="$HOME/.local/bin:/usr/local/cuda/bin:$PATH"

log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
die() { echo "$*" >&2; exit 1; }
retry() {  # flaky networks: 5 tries with growing pauses
  local n=1
  until "$@"; do
    (( n >= 5 )) && { log "failed after 5 tries: $*"; return 1; }
    log "try $n failed, retrying: $*"; sleep $(( n * 15 )); n=$(( n + 1 ))
  done
}
# sudo drops HTTP_PROXY and HTTPS_PROXY, so they are passed on explicitly.
as_root() { $SUDO env DEBIAN_FRONTEND=noninteractive ${HTTP_PROXY:+http_proxy=$HTTP_PROXY} \
  ${HTTPS_PROXY:+https_proxy=$HTTPS_PROXY} "$@"; }
apt() { retry as_root apt-get -o Acquire::Retries=5 "$@"; }
missing() { for p; do dpkg-query -W -f='${Status}' "$p" 2>/dev/null | grep -q 'ok installed' || echo "$p"; done; }

log "1/6 disk and memory"
disk_gb=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
ram_gb=$(( $(awk '/MemTotal/ {print $2}' /proc/meminfo) / 1024 / 1024 ))
log "${disk_gb} GB free disk, ${ram_gb} GB RAM"
(( disk_gb >= MIN_DISK_GB )) || die "need at least ${MIN_DISK_GB} GB free disk (set MIN_DISK_GB to override)"
(( ram_gb >= 32 )) || log "warning: ${ram_gb} GB RAM; 32 GB or more is recommended for merging and AWQ"

log "2/6 NVIDIA driver"
if ! command -v nvidia-smi >/dev/null; then
  log "installing: NVIDIA driver ${NVIDIA_DRIVER}-server"
  apt update -q
  [[ -z $(missing ubuntu-drivers-common) ]] || apt install -y -q ubuntu-drivers-common
  retry as_root ubuntu-drivers install --gpgpu "nvidia:${NVIDIA_DRIVER}-server"
  apt install -y -q "nvidia-utils-${NVIDIA_DRIVER}-server"   # nvidia-smi
  die "driver installed. It loads at boot: run 'sudo reboot', then this script again"
fi
driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1) \
  || die "nvidia-smi cannot reach the driver (error above). After a driver install or upgrade, reboot first"
(( ${driver%%.*} >= 580 )) || die "driver $driver is older than 580, which CUDA 13 needs: install nvidia-driver-${NVIDIA_DRIVER}-server (runbook, Troubleshooting), reboot, and run this script again"
vram_gb=$(( $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1) / 1024 ))
log "present: driver $driver, $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) with ${vram_gb} GB"
(( vram_gb >= MIN_VRAM_GB )) || die "need at least ${MIN_VRAM_GB} GB VRAM (set MIN_VRAM_GB to override)"

log "3/6 system packages and the CUDA toolkit"
need=$(missing git tmux htop nvtop build-essential cmake zstd pv curl ca-certificates python3-dev)
if [[ -n $need ]]; then
  log "installing:" $need
  apt update -q
  apt install -y -q $need
else
  log "present: all system packages"
fi
if command -v nvcc >/dev/null; then
  log "present: CUDA toolkit $(nvcc --version | sed -n 's/.*release \([0-9.]*\).*/\1/p')"
else  # the llama.cpp and flash-attn builds need it; without it the GGUF evaluations would run on the CPU for hours
  log "installing: CUDA toolkit $CUDA_TOOLKIT (a 3.5 GB download)"
  if [[ -n $(missing cuda-keyring) ]]; then
    . /etc/os-release
    retry curl -fsSL -o /tmp/cuda-keyring.deb \
      "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu${VERSION_ID//./}/x86_64/cuda-keyring_1.1-1_all.deb"
    as_root dpkg -i /tmp/cuda-keyring.deb
  fi
  apt update -q
  apt install -y -q "cuda-toolkit-$CUDA_TOOLKIT" || die "the CUDA toolkit did not install from developer.download.nvidia.com. If this network cannot reach it, set HTTPS_PROXY and run this script again (runbook, Slow or blocked networks)."
  command -v nvcc >/dev/null || die "nvcc not found after installing the CUDA toolkit"
fi

log "4/6 Python environments"
if command -v uv >/dev/null; then
  log "present: $(uv --version)"
else
  log "installing: uv"
  retry sh -c 'curl -LsSf https://astral.sh/uv/install.sh | sh'
fi
log "syncing .venv with uv.lock: installs only what is missing or different"
# --inexact keeps flash-attn and gguf-py, installed below and not in uv.lock, when the bootstrap runs again.
retry uv sync --locked --inexact --python 3.12 --extra train --extra quant --extra serve --extra dev
.venv/bin/python -c 'import torch; torch.zeros(1, device="cuda")' \
  || die "PyTorch cannot use the GPU (error above). It needs driver 580 or newer; the driver here is $driver"
if .venv/bin/python -c "import flash_attn" 2>/dev/null; then
  log "present: flash-attn"
else
  log "installing: flash-attn (built from source, the longest step)"
  uv pip install --python .venv/bin/python setuptools wheel packaging ninja psutil
  # Each compile job takes several GB: one job per 8 GB of RAM keeps the build from running out of memory.
  jobs=$(( ram_gb / 8 < $(nproc) ? ram_gb / 8 : $(nproc) ))
  MAX_JOBS=$(( jobs > 0 ? jobs : 1 )) retry uv pip install --python .venv/bin/python --no-build-isolation flash-attn \
    || log "warning: flash-attn did not install; training falls back to PyTorch SDPA attention"
fi
# vLLM pins its own torch, so it gets its own environment. The pipeline uses it only to serve models for evaluation.
if [[ -x .venv-vllm/bin/vllm ]]; then
  log "present: vLLM environment"
else
  log "installing: vLLM $VLLM_VERSION in .venv-vllm"
  uv venv --python 3.12 .venv-vllm
  retry uv pip install --python .venv-vllm/bin/python "vllm==${VLLM_VERSION}"
fi

log "5/6 llama.cpp (GGUF conversion, quantization and serving)"
bin=$LLAMA_CPP_DIR/build/bin
if [[ -x $bin/llama-quantize && -x $bin/llama-server && -e $bin/libggml-cuda.so ]]; then
  log "present: llama.cpp $(git -C "$LLAMA_CPP_DIR" rev-parse --short HEAD 2>/dev/null) with CUDA"
else
  log "installing: llama.cpp with CUDA in $LLAMA_CPP_DIR"
  $SUDO mkdir -p "$LLAMA_CPP_DIR" && $SUDO chown "$(id -u):$(id -g)" "$LLAMA_CPP_DIR"
  [[ -d "$LLAMA_CPP_DIR/.git" ]] || retry git clone --depth 1 --branch "$LLAMA_CPP_REF" \
    https://github.com/ggml-org/llama.cpp "$LLAMA_CPP_DIR"
  cmake -S "$LLAMA_CPP_DIR" -B "$LLAMA_CPP_DIR/build" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DLLAMA_CURL=OFF
  cmake --build "$LLAMA_CPP_DIR/build" -j"$(nproc)" --target llama-quantize llama-server
fi
# convert_hf_to_gguf.py needs the gguf package from the same checkout.
uv pip install --python .venv/bin/python -e "$LLAMA_CPP_DIR/gguf-py" sentencepiece protobuf

log "6/6 Hugging Face"
if [[ -n "${HF_TOKEN:-}" ]]; then
  .venv/bin/hf auth whoami
else
  log "HF_TOKEN is not set: downloads still work (the base model is ungated), --push-to-hub will not"
fi
log "base model $BASE_MODEL: downloads only the files not already in the cache"
# The Mistral repos ship the weights twice (HF shards and consolidated.safetensors): fetch only the HF shards.
retry .venv/bin/hf download "$BASE_MODEL" --exclude "consolidated.safetensors" "original/*"
log "bootstrap finished: next, ./scripts/run_training_pipeline.sh --smoke inside tmux, then the full run"
