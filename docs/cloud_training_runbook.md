# Cloud training runbook

One full run: build the dataset on your own machine, rent one GPU server, train, evaluate, quantize, publish, download
the results and return the server. Written for a single NVIDIA H200 (141 GB) server with 32 vCPU, 64 GB RAM and a
200 GB disk; any GPU with 80 GB or more works with the same steps (see "Other GPUs").

## What you need

- Your own machine with this repository, `uv`, and your PCI DSS dataset built with `pci-dss-mcp-build` from your
  licensed copy of PCI DSS v4.0.1. Without it the PCI DSS lookup scenarios train abstention only.
- A Hugging Face write token, for `--push-to-hub` only. The base model is ungated: downloading it needs no token.
- SSH access to a GPU server running Ubuntu 22.04 or 24.04 with the NVIDIA driver installed (`nvidia-smi` works).

## 1. On your machine: build and check the dataset

The PCI DSS text stays on your machine. The training data holds PCI DSS requirement IDs only, and a test checks that
no 8-word run of the standard's text appears in it.

```bash
uv sync --extra dev
export PCI_DSS_DATA_PATH=/path/to/pci_dss_v4_0_1.json
uv run python -m grounded_compliance.dataset_builder          # data/processed: 4,000 / 400 / 400, about 8 MB
uv run pytest                                                  # includes the PCI DSS text check
./scripts/run_training_pipeline.sh --dry-run                   # every step on a tiny model, no GPU needed
```

`data/processed/manifest.json` records the seed, the server versions and whether a licensed PCI DSS dataset was used
(`"pci_dataset": "licensed"`). Check it before you rent the server.

## 2. Copy the project to the server

```bash
rsync -avP --exclude .venv --exclude .venv-vllm --exclude artifacts --exclude dist ./ USER@SERVER:grounded-compliance-llm/
```

The evaluation runs the tools live, so the PCI DSS lookup cases need your dataset on the server too. Copy it, keep it
readable only by you, and delete it in step 7:

```bash
ssh USER@SERVER 'mkdir -m 700 -p ~/pci-dss'
scp /path/to/pci_dss_v4_0_1.json USER@SERVER:pci-dss/
```

## 3. Bootstrap the server

Work inside tmux, so a dropped SSH connection does not stop the run (`tmux attach -t train` to come back):

```bash
ssh USER@SERVER
tmux new -s train
cd grounded-compliance-llm
read -rs HF_TOKEN && export HF_TOKEN       # paste the token; it stays out of the shell history
./scripts/cloud_bootstrap.sh
```

The bootstrap checks the GPU (80 GB or more), disk (120 GB free) and RAM, installs system packages, creates the
training environment (`.venv`, from `uv.lock`), builds flash-attn, creates a separate vLLM environment
(`.venv-vllm`), builds llama.cpp with CUDA in `/opt/llama.cpp`, and downloads the base model. It is safe to re-run:
finished steps are skipped. Expect 20 to 40 minutes, most of it the flash-attn and llama.cpp builds.

## 4. Run the pipeline

```bash
export PCI_DSS_DATA_PATH=~/pci-dss/pci_dss_v4_0_1.json
./scripts/run_training_pipeline.sh --dry-run          # 2 minutes: the GPU environment works end to end
./scripts/run_training_pipeline.sh --push-to-hub
```

| Step | What it does | Estimate on one H200 |
|---|---|---|
| 1. checks | Dataset schema tests | 1 minute |
| 2. train | BF16 LoRA, 3 epochs, 750 optimizer steps | 40 to 90 minutes |
| 3. eval | Base model baseline, then the adapter against the gate | 10 to 20 minutes |
| 4. quantize | Merge, GGUF Q8_0 and Q4_K_M, AWQ 4-bit; evaluate all four files against the gate | 40 to 70 minutes |
| 5. publish | Upload four repos to Hugging Face (about 30 GB) | Depends on the uplink |

The estimates are not measured yet; replace them with the times in `artifacts/logs/` after the first run. The log of
every run is in `artifacts/logs/pipeline-*.log`, and each model server writes its own log next to it.

The pipeline stops at the first file that misses a gate in `configs/eval_harness.yaml`, before anything is
published. Read `failed_cases` and `by_category` in that file's `artifacts/eval_*.json` report.

### Resume after a failure

Each step reads the outputs of the steps before it from `artifacts/`, so you can start again from the failed step:

```bash
./scripts/run_training_pipeline.sh --from eval --push-to-hub       # checks | train | eval | quantize | publish
```

An interrupted upload resumes where it stopped: run `--from publish --push-to-hub` again.

## 5. Check the results

```bash
.venv/bin/python -c 'import json, glob
for f in sorted(glob.glob("artifacts/eval_*.json")):
    m = json.load(open(f))["metrics"]
    print(f, {k: round(v, 3) for k, v in m.items() if isinstance(v, float)})'
```

The baseline row (`eval_baseline.json`) shows the base model with the same prompt and tools; it has no gate. The other
five must pass. Compare Q4_K_M with Q8_0: if Q4_K_M loses noticeably more, recommend Q8_0 for tier 1 in the model card.

## 6. Download what to keep

```bash
./scripts/package_artifacts.sh
```

It packs the adapter, evaluation reports and logs (archive 1) and the two GGUF files (archives 2 and 3) into `dist/`
with SHA-256 checksums, and prints the `rsync` command to run on your machine. The models are also on Hugging Face
after `--push-to-hub`.

## 7. Clean up before returning the server

```bash
rm -rf ~/pci-dss
unset HF_TOKEN && rm -f ~/.cache/huggingface/token ~/.cache/huggingface/stored_tokens
history -c
```

Then revoke the Hugging Face token if you created it for this run only.

## Keep the rented hours down

The server bills by the hour, so everything that does not need the big GPU happens before or after it:

- **Before renting:** step 1 (dataset, tests, dry run) runs on your own machine. Have the token, the dataset and your
  PCI DSS file ready, so the bootstrap starts in the first minute.
- **Right after training:** copy the adapter to your machine before anything else (about 200 to 350 MB). It is the
  expensive output. The merge and the GGUF files can be rebuilt from it on a machine with 32 GB of RAM and no GPU.

  ```bash
  rsync -avP --exclude checkpoints USER@SERVER:grounded-compliance-llm/artifacts/lora_adapter ./artifacts/
  ```

- **If a step after training fails:** fix it and resume with `--from quantize` or `--from publish`. Training does
  not run again, and the adapter is already safe on your machine.
- **When the run ends:** package, download, clean up (steps 6 and 7) and delete the server at once. Check your
  provider's billing: some keep charging for a stopped server until it is deleted.

## Other GPUs

`per_device_train_batch_size` in `configs/lora_bf16.yaml` is the one setting to change: 8 for 96 GB or more, 4 for
48 to 80 GB, and 1 with `gradient_checkpointing: true` for 24 GB. Keep the effective batch at 16 by raising
`gradient_accumulation_steps` to match. Below 80 GB, set `MIN_VRAM_GB` for the bootstrap. Training then works, but
the evaluation and AWQ steps get slower.

## Troubleshooting

| Symptom | Fix |
|---|---|
| CUDA out of memory in training | Halve `per_device_train_batch_size` and double `gradient_accumulation_steps`, or set `gradient_checkpointing: true`. Resume with `--from train`. |
| `flash-attn did not install` warning | Training falls back to PyTorch SDPA attention. It is slower, not wrong. |
| `the server was not ready after 15 minutes` | Read the model server's log in `artifacts/logs/`. A port in use: `pkill -f "vllm serve"` and `pkill llama-server`. |
| A gate fails | Do not publish. Read `failed_cases` in the report. A failure in one quantized file alone points at quantization; a failure in `eval_bf16.json` points at the data or training. |
| `no dataset in data/processed` | Step 2 did not copy `data/processed`. Copy it again. |
| Disk full | The run needs about 90 GB. Delete `artifacts/hub` (staged uploads) and `~/.cache/uv`. |

## Slow or blocked networks

The bootstrap and the pipeline download from github.com, pypi.org, astral.sh and huggingface.co. From some regions and providers these are throttled or blocked, and Hugging Face and NVIDIA restrict access
from sanctioned countries. If downloads fail:

- Set `HTTPS_PROXY` (and `HTTP_PROXY`) before the bootstrap. Every download in it retries five times.
- Set `HF_ENDPOINT` to a Hugging Face mirror and `UV_DEFAULT_INDEX` to a PyPI mirror you trust.
- Or download on another machine and copy: `hf download mistralai/Mistral-7B-Instruct-v0.3 --exclude
  "consolidated.safetensors" "original/*"`, then copy `~/.cache/huggingface/hub` to the same path on the server.
- If uploads to Hugging Face are blocked, skip `--push-to-hub` and copy the model folders and reports to your own
  machine (about 35 GB), then publish from there:

  ```bash
  rsync -avP --partial --exclude hub --exclude 'lora_adapter/checkpoints' --exclude dry-run \
      USER@SERVER:grounded-compliance-llm/artifacts/ ./artifacts/
  read -rs HF_TOKEN && export HF_TOKEN
  uv run --extra dev python -m grounded_compliance.publish_hf --artifacts artifacts
  ```

Check the terms of the GPU provider and of every service you use from your location.
