#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Check the dataset, train, evaluate against the base model, quantize, evaluate every file, then publish. Every model
# file must pass the gate in configs/eval_harness.yaml or the pipeline stops before publishing. Run inside tmux.
#
#   ./scripts/run_training_pipeline.sh [--dry-run | --smoke] [--push-to-hub] [--no-quantize] [--from STEP]
#
#   --dry-run      tiny dataset and model, mock evaluation, plans for quantization and upload (any machine, no GPU)
#   --smoke        on the GPU server, before the full run: every step for real at small scale, in artifacts/smoke.
#                  Two training steps on the longest batch, 16 evaluation cases for each file, no gates, no upload
#   --from STEP    resume at checks | train | eval | quantize | publish (earlier outputs must exist)
#
# Environment: PYTHON (.venv/bin/python), BASE_MODEL (overrides configs/lora_bf16.yaml), ARTIFACTS_DIR (artifacts), DATA_DIR (data/processed),
# HF_TOKEN (for --push-to-hub), PCI_DSS_DATA_PATH (your licensed PCI DSS dataset: required when the training data was
# built with one, so the PCI DSS lookup cases test citation and not only abstention).
set -euo pipefail
cd "$(dirname "$0")/.."

DRY_RUN=0 SMOKE=0 PUSH=0 QUANTIZE=1 FROM=checks
while (( $# )); do
  case $1 in
    --dry-run) DRY_RUN=1 ;;
    --smoke) SMOKE=1 ;;
    --push-to-hub) PUSH=1 ;;
    --no-quantize) QUANTIZE=0 ;;
    --from) FROM=${2:?--from needs a step}; shift ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done
STEPS=(checks train eval quantize publish)
[[ " ${STEPS[*]} " == *" $FROM "* ]] || { echo "--from must be one of: ${STEPS[*]}" >&2; exit 2; }
run_step() {  # true when STEP is at or after --from
  local s
  for s in "${STEPS[@]}"; do [[ $s == "$FROM" ]] && return 0; [[ $s == "$1" ]] && return 1; done
}

PY=${PYTHON:-.venv/bin/python}
VLLM=.venv-vllm/bin/vllm
LLAMA_CPP=${LLAMA_CPP_DIR:-/opt/llama.cpp}
LLAMA_SERVER=$LLAMA_CPP/build/bin/llama-server
ARTIFACTS=${ARTIFACTS_DIR:-artifacts}
DATA=${DATA_DIR:-data/processed}
BASE=${BASE_MODEL:-$(sed -n 's/^base_model: *\([^ #]*\).*/\1/p' configs/lora_bf16.yaml)}
NAME=$(sed -n 's|^  repo: *[^/]*/\([^ #]*\).*|\1|p' configs/lora_bf16.yaml)
BASE_ARGS=()
[[ -n "${BASE_MODEL:-}" ]] && BASE_ARGS=(--base-model "$BASE_MODEL")
(( DRY_RUN )) && ARTIFACTS="$ARTIFACTS/dry-run" && DATA="$ARTIFACTS/data"
TRAIN_ARGS=() QUANT_ARGS=() LIMIT=() GATE=(--gate)
if (( SMOKE && ! DRY_RUN )); then  # the real code path at a scale that takes minutes
  ARTIFACTS="$ARTIFACTS/smoke" PUSH=0
  TRAIN_ARGS=(--max-steps 2) QUANT_ARGS=(--calibration-samples 16) LIMIT=(--limit 16) GATE=()
fi
mkdir -p "$ARTIFACTS/logs"
LOG="$ARTIFACTS/logs/pipeline-$(date -u +%Y%m%dT%H%M%SZ).log"
exec > >(tee -a "$LOG") 2>&1
log() { printf '\n[%s] === %s\n' "$(date -u +%FT%TZ)" "$*"; }
die() { echo "$*" >&2; exit 1; }

SERVER_PID=""
stop_server() {
  [[ -n "$SERVER_PID" ]] || return 0
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
  SERVER_PID=""
}
trap stop_server EXIT
port_free() {  # base URL. A server left over from an earlier run would be evaluated in place of the new one.
  ! curl -sf "$1/models" >/dev/null \
    || die "a server already answers at $1: stop it first (pkill -f 'vllm serve'; pkill llama-server)"
}
wait_ready() {  # base URL, server log
  local _
  for _ in $(seq 1 180); do
    curl -sf "$1/models" >/dev/null && return 0
    kill -0 "$SERVER_PID" 2>/dev/null || { echo "the server exited; last log lines:"; tail -40 "$2"; return 1; }
    sleep 5
  done
  echo "the server was not ready after 15 minutes"; tail -40 "$2"; return 1
}
serve_vllm() {  # model directory, then extra vLLM arguments
  local logf="$ARTIFACTS/logs/vllm-$(basename "$1").log"
  port_free http://127.0.0.1:8000/v1
  "$VLLM" serve "$1" --port 8000 --max-model-len 8192 --gpu-memory-utilization 0.85 \
    --enable-auto-tool-choice --tool-call-parser mistral "${@:2}" >"$logf" 2>&1 &
  SERVER_PID=$!
  wait_ready http://127.0.0.1:8000/v1 "$logf"
}
serve_gguf() {  # 8 parallel slots of 8,192 tokens each
  local logf="$ARTIFACTS/logs/llama-server-$(basename "$1").log"
  port_free http://127.0.0.1:8001/v1
  "$LLAMA_SERVER" -m "$1" --jinja -c $(( 8192 * 8 )) -np 8 -ngl 99 --temp 0 --port 8001 >"$logf" 2>&1 &
  SERVER_PID=$!
  wait_ready http://127.0.0.1:8001/v1 "$logf"
}
smoke_check() {  # report file: the tool loop worked end to end against this model server
  "$PY" - "$1" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1]))["metrics"]
ok = m["finished_rate"] > 0 and m["tool_call_validity"] > 0
sys.exit(0 if ok else f"smoke: no case finished, or none made a valid tool call ({sys.argv[1]}): tool calling does "
         f"not work end to end with this model server. Metrics: {m}")
EOF
}
evaluate() {  # endpoint, model name, report file, [--gate]. The explicit returns keep a failure visible under `||`.
  "$PY" -m grounded_compliance.evaluate --endpoint "$1" --model "$2" --output "$ARTIFACTS/$3" \
    --cases "$DATA/test.jsonl" data/eval/real_cases.jsonl "${LIMIT[@]}" "${@:4}" || return 1
  if (( SMOKE )); then smoke_check "$ARTIFACTS/$3" || return 1; fi
}

if (( DRY_RUN )); then
  export PCI_DSS_DATA_PATH=tests/fixtures/mock_pci_sample.json
  log "dry run 1/5: tiny dataset and the test suite"
  "$PY" -m grounded_compliance.dataset_builder --samples 40 --out "$DATA"
  "$PY" -m pytest -q
  log "dry run 2/5: one training step and one evaluation pass on a tiny model, real tokenizer and chat template"
  "$PY" -m grounded_compliance.train_sft --dry-run --data-dir "$DATA" --output "$ARTIFACTS/lora_adapter" "${BASE_ARGS[@]}"
  log "dry run 3/5: evaluation harness and gate (mock model)"
  "$PY" -m grounded_compliance.evaluate --mock-model --cases "$DATA/test.jsonl" --output "$ARTIFACTS/eval_bf16.json" --gate
  log "dry run 4/5: quantization plan"
  "$PY" scripts/quantize_all.py --adapter "$ARTIFACTS/lora_adapter" --out "$ARTIFACTS" --dry-run
  log "dry run 5/5: Hugging Face upload plan"
  "$PY" -m grounded_compliance.publish_hf --artifacts "$ARTIFACTS" --dry-run
  log "dry run passed: it checks the code paths, not the GPU stack. On the GPU server, run --smoke before the full run"
  exit 0
fi

# Preflight: mistakes that would otherwise show up hours into a paid run.
if [[ $FROM != publish ]]; then
  command -v nvidia-smi >/dev/null || die "no NVIDIA driver here: --smoke and the full run need the GPU server (--dry-run runs anywhere)"
  kind=$(sed -n 's/.*"pci_dataset": *"\([a-z]*\)".*/\1/p' "$DATA/manifest.json" 2>/dev/null || true)
  case $kind in
    licensed) [[ -f "${PCI_DSS_DATA_PATH:-}" ]] || die "the training data was built with a licensed PCI DSS dataset, but PCI_DSS_DATA_PATH does not name a file here: the PCI DSS lookup cases would test abstention only. Copy your dataset to this server and export PCI_DSS_DATA_PATH (runbook, steps 2 and 4)." ;;
    none) echo "note: the training data has no PCI DSS lookups (it was built without a PCI DSS dataset)" ;;
    *) die "$DATA/manifest.json is missing or says pci_dataset=\"$kind\": build the dataset on your own machine, with your licensed PCI DSS dataset or with none, and copy it here (runbook, steps 1 and 2)" ;;
  esac
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
  (( used < 2000 )) || die "the GPU already holds ${used} MiB: stop what uses it first (the audit API: docker compose -f deploy/docker-compose.yml --profile gpu down; a leftover server: pkill -f 'vllm serve'; pkill llama-server)"
  # Without this, training would start on the CPU and look hung.
  "$PY" -c 'import torch; torch.zeros(1, device="cuda")' || die "PyTorch cannot use the GPU (error above): the usual cause is an NVIDIA driver older than 580, which this PyTorch build's CUDA 13 needs (nvidia-smi shows the driver version). See the runbook's troubleshooting table."
fi
log "$( (( SMOKE )) && echo "smoke run" || echo "full run"): repo $(git rev-parse --short HEAD 2>/dev/null || echo unknown), llama.cpp $(git -C "$LLAMA_CPP" rev-parse --short HEAD 2>/dev/null || echo unknown), artifacts in $ARTIFACTS"

if run_step checks; then
  log "1/5 dataset checks"
  [[ -s "$DATA/train.jsonl" ]] || { echo "no dataset in $DATA: build it locally (docs/cloud_training_runbook.md, step 1)" >&2; exit 1; }
  "$PY" -m pytest -q tests/test_dataset_schema.py
fi

if run_step train; then
  log "2/5 BF16 LoRA training on $BASE"
  rm -f "$ARTIFACTS"/eval_*.json  # reports of an earlier adapter must not vouch for the new one
  "$PY" -m grounded_compliance.train_sft --config configs/lora_bf16.yaml --data-dir "$DATA" \
    --output "$ARTIFACTS/lora_adapter" "${BASE_ARGS[@]}" "${TRAIN_ARGS[@]}"
fi

if run_step eval; then
  log "3/5 evaluation: the base model as a baseline, then the fine-tuned adapter against the gate"
  # A local snapshot keeps vLLM from fetching the duplicate consolidated.safetensors.
  base_dir=$("$PY" -c 'import sys; from huggingface_hub import snapshot_download as s
print(s(sys.argv[1], ignore_patterns=["consolidated.safetensors", "original/*"]))' "$BASE")
  # Both runs use the package's chat template, from the adapter's tokenizer: the base model's own template drops the
  # system prompt after the first tool call. The merged, AWQ and GGUF files carry the template themselves.
  serve_vllm "$base_dir" --served-model-name "$BASE" --enable-lora --max-lora-rank 32 \
    --lora-modules "grounded=$ARTIFACTS/lora_adapter" --tokenizer "$ARTIFACTS/lora_adapter" \
    --chat-template src/grounded_compliance/assets/chat_template.jinja
  evaluate http://127.0.0.1:8000/v1 "$BASE" eval_baseline.json
  evaluate http://127.0.0.1:8000/v1 grounded eval_bf16.json "${GATE[@]}"
  stop_server
fi

if (( QUANTIZE )) && run_step quantize; then
  log "4/5 merge, quantize, and evaluate every file against the gate"
  rm -f "$ARTIFACTS"/eval_{merged,awq,q8_0,q4_k_m}.json
  "$PY" scripts/quantize_all.py --adapter "$ARTIFACTS/lora_adapter" --out "$ARTIFACTS" \
    --calibration "$DATA/train.jsonl" "${QUANT_ARGS[@]}"
  failed=()  # every file is evaluated before the pipeline stops, so one run shows which files miss a gate
  for pair in merged_bf16:eval_merged.json awq_4bit:eval_awq.json; do
    serve_vllm "$ARTIFACTS/${pair%%:*}" --served-model-name grounded
    evaluate http://127.0.0.1:8000/v1 grounded "${pair##*:}" "${GATE[@]}" || failed+=("${pair##*:}")
    stop_server
  done
  for q in q8_0 q4_k_m; do
    serve_gguf "$ARTIFACTS/gguf/$NAME-$q.gguf"
    evaluate http://127.0.0.1:8001/v1 grounded "eval_$q.json" "${GATE[@]}" || failed+=("eval_$q.json")
    stop_server
  done
  (( ${#failed[@]} == 0 )) || die "not passed: ${failed[*]}. Nothing is published; read failed_cases and by_category in each report in $ARTIFACTS."
fi

if (( SMOKE )); then
  "$PY" -m grounded_compliance.publish_hf --artifacts "$ARTIFACTS" --dry-run
  rm -rf "$ARTIFACTS"/{lora_adapter,merged_bf16,awq_4bit,gguf,hub}  # about 45 GB the full run needs
  log "smoke run passed: every step works on this server at small scale. Reports and logs are in $ARTIFACTS. Next: the full run"
  exit 0
fi

if (( PUSH )) && run_step publish; then
  log "5/5 publish to Hugging Face"
  "$PY" -m grounded_compliance.publish_hf --artifacts "$ARTIFACTS"
fi
log "pipeline finished: reports in $ARTIFACTS/eval_*.json, log in $LOG"
