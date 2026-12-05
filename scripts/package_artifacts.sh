#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Pack what to keep before the rented server is returned, with SHA-256 checksums, and print the download and
# cleanup commands. The full set is also on Hugging Face after --push-to-hub; these archives are the local copy.
#
#   ./scripts/package_artifacts.sh
set -euo pipefail
cd "$(dirname "$0")/.."

A=${ARTIFACTS_DIR:-artifacts}
DIST=dist
NAME=$(sed -n 's|^  repo: *[^/]*/\([^ #]*\).*|\1|p' configs/lora_bf16.yaml)
mkdir -p "$DIST"

pack() {  # archive name, then paths
  tar -cf - "${@:2}" | pv -q | zstd -T0 -3 -q -f -o "$DIST/$1"
  echo "packed $DIST/$1 ($(du -h "$DIST/$1" | cut -f1))"
}

# 1: small and always wanted: the adapter, every evaluation report, logs and the dataset manifest (~300 MB).
pack 1_essential_adapter_and_reports.tar.zst --exclude="$A/lora_adapter/checkpoints" \
  "$A/lora_adapter" "$A"/eval_*.json "$A/logs" data/processed/manifest.json
# 2 and 3: optional local models for llama.cpp or Ollama.
if [[ -f "$A/gguf/$NAME-q4_k_m.gguf" ]]; then pack 2_gguf_q4_k_m.tar.zst "$A/gguf/$NAME-q4_k_m.gguf"; fi
if [[ -f "$A/gguf/$NAME-q8_0.gguf" ]]; then pack 3_gguf_q8_0.tar.zst "$A/gguf/$NAME-q8_0.gguf"; fi
(cd "$DIST" && sha256sum ./*.tar.zst > SHA256SUMS.txt)

host=$(hostname -I 2>/dev/null | awk '{print $1}')
cat <<EOF

Download, on your own machine (add 2_ and 3_ only if you want the GGUF files):
  rsync -avP --partial ${USER}@${host:-SERVER}:$(pwd)/dist/ ./dist/
  (cd dist && sha256sum -c SHA256SUMS.txt)
  for f in dist/*.tar.zst; do zstd -dc "\$f" | tar -xf -; done

Before returning the server, on the server:
  unset HF_TOKEN && rm -f ~/.cache/huggingface/token ~/.cache/huggingface/stored_tokens
  history -c
EOF
