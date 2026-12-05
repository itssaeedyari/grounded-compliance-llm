#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Check the dataset, train, evaluate against the base model, quantize, evaluate every file, then publish. Every model
# file must pass the gate in configs/eval_harness.yaml or the pipeline stops before publishing. Run inside tmux.
#
#   ./scripts/run_training_pipeline.sh [--dry-run] [--push-to-hub] [--no-quantize] [--from STEP]
#
#   --dry-run      tiny dataset and model, mock evaluation, plans for quantization and upload (any machine, no GPU)
#   --from STEP    resume at checks | train | eval | quantize | publish (earlier outputs must exist)
#
# Environment: PYTHON (.venv/bin/python), BASE_MODEL (overrides configs/lora_bf16.yaml), ARTIFACTS_DIR (artifacts), DATA_DIR (data/processed),
# HF_TOKEN (for --push-to-hub), PCI_DSS_DATA_PATH (your licensed PCI DSS dataset; without it the PCI DSS lookup cases
# test abstention instead of citation).
set -euo pipefail
cd "$(dirname "$0")/.."

DRY_RUN=0 PUSH=0 QUANTIZE=1 FROM=checks
while (( $# )); do
  case $1 in
    --dry-run) DRY_RUN=1 ;;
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
LLAMA_SERVER=${LLAMA_CPP_DIR:-/opt/llama.cpp}/build/bin/llama-server
ARTIFACTS=${ARTIFACTS_DIR:-artifacts}
DATA=${DATA_DIR:-data/processed}
BASE=${BASE_MODEL:-$(sed -n 's/^base_model: *\([^ #]*\).*/\1/p' configs/lora_bf16.yaml)}
NAME=$(sed -n 's|^  repo: *[^/]*/\([^ #]*\).*|\1|p' configs/lora_bf16.yaml)
BASE_ARGS=()
[[ -n "${BASE_MODEL:-}" ]] && BASE_ARGS=(--base-model "$BASE_MODEL")
(( DRY_RUN )) && ARTIFACTS="$ARTIFACTS/dry-run" && DATA="$ARTIFACTS/data"
mkdir -p "$ARTIFACTS/logs"
LOG="$ARTIFACTS/logs/pipeline-$(date -u +%Y%m%dT%H%M%SZ).log"
exec > >(tee -a "$LOG") 2>&1
log() { printf '\n[%s] === %s\n' "$(date -u +%FT%TZ)" "$*"; }

SERVER_PID=""
stop_server() {
  [[ -n "$SERVER_PID" ]] || return 0
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
  SERVER_PID=""
}
trap stop_server EXIT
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
  "$VLLM" serve "$1" --port 8000 --max-model-len 8192 --gpu-memory-utilization 0.85 \
    --enable-auto-tool-choice --tool-call-parser mistral "${@:2}" >"$logf" 2>&1 &
  SERVER_PID=$!
  wait_ready http://127.0.0.1:8000/v1 "$logf"
}
serve_gguf() {  # 8 parallel slots of 8,192 tokens each
  local logf="$ARTIFACTS/logs/llama-server-$(basename "$1").log"
  "$LLAMA_SERVER" -m "$1" --jinja -c $(( 8192 * 8 )) -np 8 -ngl 99 --temp 0 --port 8001 >"$logf" 2>&1 &
  SERVER_PID=$!
  wait_ready http://127.0.0.1:8001/v1 "$logf"
}
evaluate() {  # endpoint, model name, report file, [--gate]
  "$PY" -m grounded_compliance.evaluate --endpoint "$1" --model "$2" --output "$ARTIFACTS/$3" \
    --cases "$DATA/test.jsonl" data/eval/real_cases.jsonl "${@:4}"
}

if (( DRY_RUN )); then
  export PCI_DSS_DATA_PATH=tests/fixtures/mock_pci_sample.json
  log "dry run 1/5: tiny dataset and the test suite"
  "$PY" -m grounded_compliance.dataset_builder --samples 40 --out "$DATA"
  "$PY" -m pytest -q
  log "dry run 2/5: one training step on a tiny model with the real tokenizer and chat template"
  "$PY" -m grounded_compliance.train_sft --dry-run --data-dir "$DATA" --output "$ARTIFACTS/lora_adapter" "${BASE_ARGS[@]}"
  log "dry run 3/5: evaluation harness and gate (mock model)"
  "$PY" -m grounded_compliance.evaluate --mock-model --cases "$DATA/test.jsonl" --output "$ARTIFACTS/eval_bf16.json" --gate
  log "dry run 4/5: quantization plan"
  "$PY" scripts/quantize_all.py --adapter "$ARTIFACTS/lora_adapter" --out "$ARTIFACTS" --dry-run
  log "dry run 5/5: Hugging Face upload plan"
  "$PY" -m grounded_compliance.publish_hf --artifacts "$ARTIFACTS" --dry-run
  log "dry run passed"
  exit 0
fi

if run_step checks; then
  log "1/5 dataset checks"
  [[ -s "$DATA/train.jsonl" ]] || { echo "no dataset in $DATA: build it locally (docs/cloud_training_runbook.md, step 1)" >&2; exit 1; }
  "$PY" -m pytest -q tests/test_dataset_schema.py
fi

if run_step train; then
  log "2/5 BF16 LoRA training on $BASE"
  "$PY" -m grounded_compliance.train_sft --config configs/lora_bf16.yaml --data-dir "$DATA" \
    --output "$ARTIFACTS/lora_adapter" "${BASE_ARGS[@]}"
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
  evaluate http://127.0.0.1:8000/v1 grounded eval_bf16.json --gate
  stop_server
fi

if (( QUANTIZE )) && run_step quantize; then
  log "4/5 merge, quantize, and evaluate every file against the gate"
  "$PY" scripts/quantize_all.py --adapter "$ARTIFACTS/lora_adapter" --out "$ARTIFACTS"
  for pair in merged_bf16:eval_merged.json awq_4bit:eval_awq.json; do
    serve_vllm "$ARTIFACTS/${pair%%:*}" --served-model-name grounded
    evaluate http://127.0.0.1:8000/v1 grounded "${pair##*:}" --gate
    stop_server
  done
  for q in q8_0 q4_k_m; do
    serve_gguf "$ARTIFACTS/gguf/$NAME-$q.gguf"
    evaluate http://127.0.0.1:8001/v1 grounded "eval_$q.json" --gate
    stop_server
  done
fi

if (( PUSH )) && run_step publish; then
  log "5/5 publish to Hugging Face"
  "$PY" -m grounded_compliance.publish_hf --artifacts "$ARTIFACTS"
fi
log "pipeline finished: reports in $ARTIFACTS/eval_*.json, log in $LOG"
