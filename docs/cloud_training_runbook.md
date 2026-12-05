# Cloud training runbook

One full run: build the dataset on your own machine, rent one GPU server, train, evaluate, quantize, publish, download
the results and return the server. Written for a single NVIDIA H200 (141 GB) server with 32 vCPU, 64 GB RAM and a
200 GB disk; any GPU with 80 GB or more works with the same steps (see "Other GPUs").

## What you need

- Your own machine with this repository, `uv`, and your PCI DSS dataset built with `pci-dss-mcp-build` from your
  licensed copy of PCI DSS v4.0.1. Without it the PCI DSS lookup scenarios train abstention only.
- A Hugging Face write token, for `--push-to-hub` only. The base model is ungated: downloading it needs no token.
- SSH access to a GPU server running Ubuntu 22.04 or 24.04, as a user with `sudo`. A plain image is enough: the
  bootstrap in step 3 installs what is missing, the NVIDIA driver included. An image that already has the driver
  needs version 580 or newer, because the PyTorch build in `uv.lock` uses CUDA 13.

## 1. On your machine: build and check the dataset

The PCI DSS text stays on your machine. The training data holds PCI DSS requirement IDs only, and a test checks that
no 8-word run of the standard's text appears in it.

`pci-dss-mcp-build` writes a folder, not one file: `pci_dss_v4_0_1.json` and, next to it, `embeddings.npy`,
`embeddings.meta.json` and `models/` (about 90 MB). The PCI DSS server's search reads all of them. Without the
embedding files it falls back to keyword search, which returns different results from the ones the model trains on.
Keep the whole folder together, outside the repository (here `~/pci-dss`), wherever the tools run.

```bash
uv sync --extra dev --extra serve --extra train                # the dry run trains a tiny model: it needs torch
export PCI_DSS_DATA_PATH=~/pci-dss/pci_dss_v4_0_1.json
uv run python -c 'from pci_dss_mcp.data_loader import load_dataset; print(load_dataset().engine.status)'   # must print hybrid (BM25 + ...), not lexical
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

The evaluation runs the tools live, so the PCI DSS lookup cases need your dataset on the server too, with its
embedding files. Copy the whole folder, keep it readable only by you, and delete it in step 7:

```bash
scp -r ~/pci-dss USER@SERVER:
ssh USER@SERVER 'chmod 700 ~/pci-dss'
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

Each step checks what the server already has, logs `present: ...` or `installing: ...`, and installs only what is
missing. It is safe to run again.

| Step | Checks | Installs when missing |
|---|---|---|
| 1 | Free disk (120 GB) and RAM | Nothing: it stops when the disk is too small |
| 2 | `nvidia-smi`, driver 580 or newer, GPU memory (80 GB) | The driver, `nvidia-driver-580-server` with Ubuntu's `ubuntu-drivers`. It then stops: run `sudo reboot` and the bootstrap again |
| 3 | System packages, the CUDA compiler (`nvcc`) | The missing packages; the CUDA 13.0 toolkit from NVIDIA's apt repository (a 3.5 GB download) |
| 4 | `uv`, `.venv` against `uv.lock`, PyTorch on the GPU, flash-attn, `.venv-vllm` | `uv`; the packages `uv.lock` lists; flash-attn, built from source; vLLM in its own environment, because it pins its own PyTorch |
| 5 | llama.cpp built with CUDA in `/opt/llama.cpp` | llama.cpp, cloned and built |
| 6 | The base model in the Hugging Face cache | The files not yet downloaded |

On a plain image, expect 30 to 60 minutes plus one reboot, most of it the flash-attn and llama.cpp builds.

## 4. Run the pipeline

```bash
export PCI_DSS_DATA_PATH=~/pci-dss/pci_dss_v4_0_1.json
./scripts/run_training_pipeline.sh --dry-run          # 2 minutes: the code paths, on a tiny model
./scripts/run_training_pipeline.sh --smoke            # about 25 minutes: every step for real, at small scale
./scripts/run_training_pipeline.sh --push-to-hub
```

The dry run uses a tiny model, a mock evaluation and plans, so it cannot see a problem in the GPU stack. The smoke
run can: it takes two training steps with the real model on the longest batch (which shows whether the configured
batch fits the GPU), runs the validation pass, serves the adapter with vLLM, merges, builds both GGUF files and the
AWQ model, serves each one and runs 16 evaluation cases against it, and stages the upload. It applies no gates and
uploads nothing: it only has to finish. It works in `artifacts/smoke` and deletes its model files when it passes. Fix
what it reports before the full run; from then on the full run repeats the same steps at full scale.

The smoke run and the full run stop before they start when:

- the training data was built with your licensed PCI DSS dataset and `PCI_DSS_DATA_PATH` does not name a file on the
  server (the PCI DSS lookup cases would test abstention only);
- `data/processed/manifest.json` is missing, or the data was built with the mock PCI DSS dataset from the tests;
- something already uses the GPU, such as the audit API or a model server left over from an earlier run.

| Step | What it does | Estimate on one H200 |
|---|---|---|
| 1. checks | Dataset schema tests | 1 minute |
| 2. train | BF16 LoRA, 3 epochs, 750 optimizer steps | 50 to 120 minutes |
| 3. eval | Base model baseline, then the adapter against the gate | 10 to 20 minutes |
| 4. quantize | Merge, GGUF Q8_0 and Q4_K_M, AWQ 4-bit; evaluate all four files against the gate | 40 to 70 minutes |
| 5. publish | Upload four repos to Hugging Face (about 30 GB) | Depends on the uplink |

The estimates are not measured yet; replace them with the times in `artifacts/logs/` after the first run. The log of
every run is in `artifacts/logs/pipeline-*.log`, and each model server writes its own log next to it.

The pipeline stops when the adapter misses a gate in `configs/eval_harness.yaml`. After quantization it evaluates
all four files and then stops if any of them missed one, so one run shows every file that fails. Nothing is
published in either case. Read `failed_cases` and `by_category` in each `artifacts/eval_*.json` report.

### Resume after a failure

Each step reads the outputs of the steps before it from `artifacts/`, so you can start again from the failed step:

```bash
./scripts/run_training_pipeline.sh --from eval --push-to-hub       # checks | train | eval | quantize | publish
```

An interrupted upload resumes where it stopped: run `--from publish --push-to-hub` again.

Re-running `train` deletes every evaluation report, and re-running `quantize` deletes the reports of the four files
it rebuilds, so a report on disk always belongs to the model files on disk. Publishing refuses every model file
that has no passing gate report of its own.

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

Change `per_device_train_batch_size` and `gradient_accumulation_steps` in `configs/lora_bf16.yaml` together, so the
effective batch stays 16: 8 x 2 for 80 GB or more, 4 x 4 for 48 GB, 1 x 16 for 24 GB. These sizes are estimates with
`gradient_checkpointing: true`, the default: the first batch is 8 rows of about 5,000 tokens, which needs about 200 GB
without checkpointing and about 55 GB with it. The smoke run measures it. Below 80 GB, set `MIN_VRAM_GB` for the
bootstrap. Training then works, but the evaluation and AWQ steps get slower.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `driver installed. It loads at boot` | Expected on a plain image: `sudo reboot`, then run the bootstrap again. |
| `nvidia-smi cannot reach the driver` or `Driver/library version mismatch` | A driver was installed or upgraded and the old one is still loaded: `sudo reboot`. |
| `driver ... is older than 580` or `PyTorch cannot use the GPU` | Install the newer driver and reboot: `sudo apt-get install -y ubuntu-drivers-common && sudo ubuntu-drivers install --gpgpu nvidia:580-server && sudo apt-get install -y nvidia-utils-580-server`. |
| CUDA out of memory in training | It shows in the first step, so the smoke run finds it. Halve `per_device_train_batch_size` and double `gradient_accumulation_steps`, and keep `gradient_checkpointing: true`. Run `--smoke` again, or resume the full run with `--from train`. |
| `flash-attn did not install` warning | Training falls back to PyTorch SDPA attention. It is slower, not wrong. |
| `the server was not ready after 15 minutes` | Read the model server's log in `artifacts/logs/`. |
| `a server already answers at ...` or `the GPU already holds ...` | A model server from an earlier run, or the audit API, is still running: `pkill -f "vllm serve"`, `pkill llama-server`, or `docker compose -f deploy/docker-compose.yml --profile gpu down`. |
| `smoke: no case finished, or none made a valid tool call` | Tool calling does not work with that model server. Read its log in `artifacts/smoke/logs/` and the report's `failed_cases`: the usual causes are a vLLM or llama.cpp version that changed a flag or the tool call format. |
| The smoke run failed and left files | `rm -rf artifacts/smoke` frees about 45 GB once you have read its logs. |
| A gate fails | Do not publish. Read `failed_cases` in the report. A failure in one quantized file alone points at quantization; a failure in `eval_bf16.json` points at the data or training. |
| `no dataset in data/processed` | Step 2 did not copy `data/processed`. Copy it again. |
| Disk full | The run needs about 90 GB. Delete `artifacts/hub` (staged uploads) and `~/.cache/uv`. |

## Slow or blocked networks

The bootstrap and the pipeline download from github.com, pypi.org, astral.sh and huggingface.co, and the bootstrap
gets the CUDA toolkit from developer.download.nvidia.com when the image has none. From some regions and providers
these are throttled or blocked, and Hugging Face and NVIDIA restrict access from sanctioned countries. If downloads
fail:

- Set `HTTPS_PROXY` (and `HTTP_PROXY`) before the bootstrap. Every download in it retries five times, and it passes
  the proxy to apt, which `sudo` would otherwise hide from it.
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
