---
language:
- en
license: apache-2.0
base_model: mistralai/Mistral-7B-Instruct-v0.3
base_model_relation: finetune
library_name: transformers
pipeline_tag: text-generation
tags:
- mistral
- compliance
- fintech
- payments
- mcp
- tool-use
- pci-dss
- owasp-asvs
- privacy
- security
---

# grounded-compliance-llm

[![CI](https://github.com/itssaeedyari/grounded-compliance-llm/actions/workflows/ci.yml/badge.svg)](https://github.com/itssaeedyari/grounded-compliance-llm/actions/workflows/ci.yml)
[![License](https://img.shields.io/github/license/itssaeedyari/grounded-compliance-llm)](https://github.com/itssaeedyari/grounded-compliance-llm/blob/main/LICENSE)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Status](https://img.shields.io/badge/status-experimental-yellow)

A compliance assistant for payments and fintech engineering teams that cites only what its tools return. It answers
questions about OWASP ASVS 5.0, PCI DSS v4.0.1 and data privacy laws, and reviews code, configs, HTTP headers and
payment pages. Every requirement ID in an answer comes from a tool result. When the tools find nothing, it says so.

> **Advisory tool only.** It does not constitute legal or QSA compliance certification. Proprietary PCI DSS text is
> excluded and must be supplied locally by licensed users.

This repository holds both halves of the project:

- **The runtime:** the `grounded-compliance` command and audit API. It runs the tool loop against the three MCP
  servers below, in one process, and checks every answer with CitationGuard.
- **The training pipeline:** dataset builder, LoRA fine-tune of `mistralai/Mistral-7B-Instruct-v0.3`, live
  evaluation, quantization (AWQ 4-bit, GGUF Q4_K_M and Q8_0) and publishing to Hugging Face.

| Tool server (pinned) | Covers |
|---|---|
| [`mcp-server-asvs-security-assistant==0.2.0`](https://pypi.org/project/mcp-server-asvs-security-assistant/) | OWASP ASVS 5.0 lookups, code, header and infrastructure scans |
| [`mcp-server-pci-dss-compliance-assistant==2.0.0`](https://pypi.org/project/mcp-server-pci-dss-compliance-assistant/) | PCI DSS v4.0.1 lookups (your own licensed dataset), code and payment page scans |
| [`mcp-server-privacy-compliance-assistant==0.2.4`](https://pypi.org/project/mcp-server-privacy-compliance-assistant/) | Privacy rules, cross-border transfers, consent and jurisdictions |

## How it works

```mermaid
flowchart LR
    U[Question + code or config] --> O[grounded-compliance<br>tool loop]
    O -- "prompt (card numbers and secrets masked)<br>+ 12 tools" --> M[Model server<br>llama.cpp / Ollama / vLLM]
    M -- tool calls --> O
    O -- "arguments, plus the raw submitted code<br>for scans" --> T[ASVS, PCI DSS and privacy<br>MCP servers, in process]
    T -- results --> O
    M -- answer --> G[CitationGuard]
    O -. tool results .-> G
    G --> A[Answer: every ID in it<br>was in a tool result]
```

1. The model sees the question with card numbers and secrets masked, the system prompt and 12 tools (about 1,100
   tokens of tool definitions, instead of about 8,600 for all 27 tools of the three servers).
2. The model calls tools. For scans it never copies code into the arguments: the tool loop passes the submitted
   content to the scanner unmasked.
3. The answer gives a verdict for each finding, with the requirement IDs from the results. It never calls code
   "compliant" (a clean scan means the scan found no violation of the rules it checks) and never suggests fixes.
4. CitationGuard compares every ID in the answer with the tool results and removes any ID that was not in one.

The model was trained against the exact tool outputs of the pinned server versions, and the same code runs the tools
in the dataset builder, the evaluator and the runtime.

## Pick a tier

All tiers run the same audit API and tools. Only the model file and the model server change.

| Tier | For | Model file | Model server | Memory | Throughput |
|---|---|---|---|---|---|
| 1. Laptop or CPU server | One developer, air-gapped review | GGUF Q4_K_M (4.4 GB) | llama.cpp or Ollama | 8 GB RAM, 16 GB recommended | TBD |
| 2. Entry GPU or CI runner | A team, pull request checks | AWQ 4-bit (4.2 GB) or GGUF Q8_0 (7.7 GB) | vLLM, or llama.cpp with GPU offload | 8 to 12 GB VRAM, Ampere or newer for AWQ | TBD |
| 3. Production GPU | Many concurrent audits | Merged BF16 (14.5 GB) | vLLM | 24 GB VRAM or more | TBD |

Memory is the model file plus a KV cache of 128 KiB per token: 1 GiB for one 8,192-token conversation. The audit
API itself needs about 100 MB, or about 275 MB with a licensed PCI DSS dataset that includes embeddings. Throughput
will be measured on real hardware after the first training run.

Every quantized file is evaluated with the same test set and the same gates as the BF16 model before it is published.
Prefer Q8_0 over Q4_K_M when you have the memory: see the evaluation table.

## Quick start

Install the runtime (Python 3.11 or newer):

```bash
pip install "grounded-compliance-llm[serve] @ git+https://github.com/itssaeedyari/grounded-compliance-llm"
```

For PCI DSS lookups, build the dataset from your licensed copy of the standard with `pci-dss-mcp-build` (part of
`mcp-server-pci-dss-compliance-assistant`) and point `PCI_DSS_DATA_PATH` at the JSON file in the folder it writes. Keep
the embedding files in that folder next to it: without them the PCI DSS search is keyword only, which is not what the
model was trained on. Without the dataset the PCI DSS lookups report that no dataset is installed, and the model says
it has no evidence. The PCI DSS code scanners work without it.

Then start a model server and ask through `grounded-compliance`. Always go through it: it sends the system prompt and
the tools, runs the tools and checks the answer. A bare chat with the model has no tools and no guard.

**Tier 1, llama.cpp**

```bash
llama-server -hf itssaeedyari/grounded-compliance-mistral-7b-GGUF:Q4_K_M --jinja -c 8192 --temp 0 --port 8000
grounded-compliance ask "Does this handler meet PCI DSS and ASVS?" --file app.py --language python
```

**Tier 1, Ollama:** download the GGUF file and the `Modelfile` from the
[GGUF repo](https://huggingface.co/itssaeedyari/grounded-compliance-mistral-7b-GGUF) into one folder, then:

```bash
ollama create grounded-compliance -f Modelfile
grounded-compliance ask --llm http://localhost:11434/v1 --model grounded-compliance "What does ASVS require for password length?"
```

The Ollama template follows the training format, but Ollama does not pass tool-call IDs, so this path is close to,
not identical with, the llama.cpp path the pipeline evaluates.

**Tier 2, vLLM with AWQ**

```bash
vllm serve itssaeedyari/grounded-compliance-mistral-7b-AWQ --served-model-name grounded --max-model-len 8192 \
    --enable-auto-tool-choice --tool-call-parser mistral --port 8000
grounded-compliance ask "Which privacy rules apply to a breach affecting users in Germany?"
```

**Tier 3, vLLM with BF16:** the same command with `itssaeedyari/grounded-compliance-mistral-7b`.

**Audit API with Docker:** the compose file runs the audit API read-only and bound to localhost, next to a llama.cpp
(`--profile cpu`) or vLLM (`--profile gpu`) model server. See [docs/deployment.md](https://github.com/itssaeedyari/grounded-compliance-llm/blob/main/docs/deployment.md).

```bash
docker compose -f deploy/docker-compose.yml --profile cpu up -d
curl -s localhost:8080/audit -H 'content-type: application/json' \
    -d '{"question": "Review this config for ASVS issues.", "content": "server_tokens on;", "language": "nginx"}'
```

`grounded-compliance ask` prints the answer and the CitationGuard result as JSON. It exits with status 3 when the
guard removed an ID or the model did not finish within three tool rounds, so a CI job can fail on it. The `--llm`
and `--model` options (or `LLM_BASE_URL` and `LLM_MODEL`) select any OpenAI-compatible endpoint.

## Evaluation

The evaluator runs the full tool loop against a live model server and scores the raw answer, before CitationGuard:

- **tool call validity:** tool calls name a real tool with valid arguments
- **tool selection accuracy:** the expected tools were called
- **grounded ID precision:** the share of cited IDs that appear in a tool result
- **hallucination rate:** the share of answers with at least one ID that is not in a tool result
- **abstention accuracy:** the model says it has no evidence, and cites nothing, exactly when no tool result holds an ID
- **compliance claim rate:** the share of answers that call something compliant

<!-- eval:start -->
_Not measured yet: the table is filled from the pipeline's evaluation reports at publish time._
<!-- eval:end -->

The first row is the base model with the same prompt and tools, so the table shows what the fine-tune adds. The
release gates are in [configs/eval_harness.yaml](https://github.com/itssaeedyari/grounded-compliance-llm/blob/main/configs/eval_harness.yaml): a model file that misses one is not
published.

## Training

Training data is generated by calling the pinned MCP servers: 4,000 training, 400 validation and 400 test
conversations over 16 scenarios, about 17% of them abstentions. Test questions use requirements, topics and code
held out from training. The fine-tune is BF16 LoRA (r=32, alpha=64, all linear layers, three epochs) with loss on
the assistant turns only.

```bash
uv sync --extra dev --extra train
PCI_DSS_DATA_PATH=~/pci-dss/pci_dss_v4_0_1.json uv run python -m grounded_compliance.dataset_builder
uv run pytest
./scripts/run_training_pipeline.sh --dry-run      # every step on a tiny model, on any machine
```

The full run needs one GPU with 80 GB or more. On that server, `--smoke` first runs every step for real at small
scale, so a problem in the GPU stack shows in minutes and not after training. Steps, timing and recovery are in
[docs/cloud_training_runbook.md](https://github.com/itssaeedyari/grounded-compliance-llm/blob/main/docs/cloud_training_runbook.md).

## Licensing

- Code, model weights and the dataset builder: Apache-2.0. The base model, Mistral-7B-Instruct-v0.3, is Apache-2.0.
- PCI DSS: no text of the standard is in this repository, the training data or the model files. PCI DSS lookup
  results are reduced to requirement IDs before the model sees them, in training and at runtime. Licensed users
  build their own dataset locally.
- OWASP ASVS: requirement excerpts in the training data come from OWASP ASVS 5.0, licensed CC BY-SA 4.0.
- See [NOTICE](https://github.com/itssaeedyari/grounded-compliance-llm/blob/main/NOTICE) for trademarks.

## Limitations

- The model knows only what the three tools return. Questions outside OWASP ASVS, PCI DSS and the privacy servers'
  coverage get a "no evidence" answer.
- PCI DSS lookups answer with requirement IDs only. The wording stays in your own licensed dataset.
- Scanners are pattern-based. A clean scan is not proof of compliance, and the model says so.
- Privacy results are guidance, not legal advice.
- The model is trained against the pinned server versions. A new server version needs a new dataset, an evaluation
  and usually a retrain.
- English only.
