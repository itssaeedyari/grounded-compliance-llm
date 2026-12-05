# Deployment

The runtime has two parts:

- **The audit API** (`grounded-compliance serve`, or the `audit-api` container): the tool loop, CitationGuard and
  the three MCP servers in one process. About 100 MB of memory, or about 275 MB with a licensed PCI DSS dataset that
  includes embeddings. No GPU.
- **A model server** with an OpenAI-compatible API: llama.cpp's `llama-server`, Ollama or vLLM.

The audit API sends questions and submitted content only to the model server you configure, and it logs only which tools ran,
whether the guard passed and how long the audit took. Questions, submitted content and answers are not logged.

## Choose the model file

| Tier | Model file | Model server | Memory |
|---|---|---|---|
| 1. Laptop or CPU server | `grounded-compliance-mistral-7b-q4_k_m.gguf` | llama.cpp or Ollama | 8 GB RAM, 16 GB recommended |
| 2. Entry GPU or CI runner | `-AWQ` repo, or the `q8_0.gguf` file | vLLM, or llama.cpp with `-ngl 99` | 8 to 12 GB VRAM |
| 3. Production GPU | the main repo (merged BF16) | vLLM | 24 GB VRAM or more |

Each conversation needs up to 1 GiB of KV cache on top of the model file (8,192 tokens at 128 KiB per token). With
vLLM, concurrent audits share the GPU memory left after the weights. With llama.cpp, `-np N -c $((8192 * N))` serves N
audits at once and needs N GiB for the cache.

## Docker Compose

`deploy/docker-compose.yml` runs the audit API next to one model server.

```bash
mkdir -p deploy/models deploy/pci-dss
# Tier 1: the GGUF file
hf download itssaeedyari/grounded-compliance-mistral-7b-GGUF grounded-compliance-mistral-7b-q4_k_m.gguf --local-dir deploy/models
# Tier 2: the AWQ model, in the folder name the compose file expects
hf download itssaeedyari/grounded-compliance-mistral-7b-AWQ --local-dir deploy/models/awq_4bit
# Optional: your PCI DSS dataset folder, built with pci-dss-mcp-build from your licensed copy of the standard.
# Copy all of it: the search needs embeddings.npy, embeddings.meta.json and models/ next to the JSON file.
cp -r ~/pci-dss/. deploy/pci-dss/

docker compose -f deploy/docker-compose.yml --profile cpu up -d --build    # or --profile gpu
curl -s localhost:8080/healthz
```

| Variable | Default | Use |
|---|---|---|
| `MODELS_DIR` | `./models` (next to the compose file) | Folder with the model files |
| `GGUF_FILE` | `grounded-compliance-mistral-7b-q4_k_m.gguf` | GGUF file for `--profile cpu` |
| `VLLM_MODEL_DIR` | `awq_4bit` | Model folder inside `MODELS_DIR` for `--profile gpu`; a merged BF16 folder works too |
| `VLLM_TAG` | `v0.34.0` | vLLM image tag |
| `PCI_DSS_DIR` | `./pci-dss` | Folder with `pci_dss_v4_0_1.json` and its embedding files |

The `--profile gpu` service needs the NVIDIA driver and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
On a server set up with `scripts/cloud_bootstrap.sh`, NVIDIA's apt repository is usually there already (the
bootstrap adds it with the CUDA toolkit); if apt cannot find the package, follow that guide.

```bash
curl -fsSL https://get.docker.com | sudo sh && sudo usermod -aG docker $USER    # then log in again
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
docker run --rm --gpus all ubuntu nvidia-smi                                   # shows the GPU
```

The audit API container is read-only, runs as a
non-root user with no capabilities, is limited to 512 MB and is published on 127.0.0.1 only. Put a reverse proxy with
authentication in front of it before you expose it to other machines: the API has no authentication of its own.

The `llama.cpp:server` image tag floats. Pin it to a digest for production.

## Without Docker

```bash
pip install "grounded-compliance-llm[serve] @ git+https://github.com/itssaeedyari/grounded-compliance-llm"
export PCI_DSS_DATA_PATH=~/pci-dss/pci_dss_v4_0_1.json    # optional; keep the embedding files next to it
llama-server -m grounded-compliance-mistral-7b-q4_k_m.gguf --jinja -c 8192 --temp 0 --port 8000 &
grounded-compliance serve --llm http://localhost:8000/v1 --port 8080
```

`--jinja` is required: it makes llama-server use the chat template in the GGUF file, which carries the tool calling
format the model was trained on. For vLLM, `--enable-auto-tool-choice --tool-call-parser mistral` does the same.

## The audit API

`POST /audit` takes `question` (1 to 4,000 characters), and optionally `content` (code, a config, HTTP headers or HTML,
up to 200,000 characters) and `language`:

```bash
curl -s localhost:8080/audit -H 'content-type: application/json' -d @- <<'EOF'
{"question": "Does this handler meet PCI DSS and ASVS?", "language": "python",
 "content": "import hashlib\npassword_hash = hashlib.md5(password.encode()).hexdigest()\n"}
EOF
```

The response holds `answer` (after CitationGuard), `guard` (`passed`, `cited`, `ungrounded`), `finished` (false when
the model was still calling tools after three rounds) and `tool_calls` (name, arguments and status of each call). A
model server error returns HTTP 502.

`ASVS_MCP_RATE_LIMIT` caps tool calls per minute inside the audit API: the compose file sets 600 for CI pipelines that
audit many pull requests at once.

## In CI

`grounded-compliance ask` exits with status 3 when CitationGuard removed an ID or the model did not finish, and 0
otherwise. It does not fail on findings: read the answer, or the scan results in `tool_calls` from the audit API, to
decide what blocks a merge.

```bash
grounded-compliance ask "Review this change for ASVS and PCI DSS issues." --file src/payments/refund.py \
    --language python --llm "$LLM_BASE_URL" > audit.json
```

## Upgrading

The model was trained against the exact outputs of the pinned MCP server versions in `pyproject.toml`. Do not upgrade
a server on its own: a new server version needs a new dataset, an evaluation run and usually a retrain, released as a
new version of this project.
