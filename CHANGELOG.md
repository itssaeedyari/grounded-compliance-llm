# Changelog

Notable changes to this project, newest first. Each released version links to its full release notes. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

The first version. It is tagged 0.1.0 once the first training run passes every gate and the models are on Hugging Face.

### Added

- **The runtime.** `grounded-compliance ask` and the audit API (`grounded-compliance serve`, `POST /audit`) run the tool loop against the three pinned MCP servers in one process. Card numbers and secrets are masked in the prompt, PCI DSS lookups reach the model as requirement IDs only, and CitationGuard removes every requirement ID that no tool result holds. `ask` exits with status 3 when the guard removed an ID or the model did not finish.
- **Docker deployment.** A read-only, non-root audit API image and a compose file with a llama.cpp (`--profile cpu`) or vLLM (`--profile gpu`) model server, published on localhost only.
- **The training pipeline.** A dataset builder (4,000 / 400 / 400 traces from real tool calls, PCI DSS IDs only), a BF16 LoRA fine-tune of Mistral-7B-Instruct-v0.3, live evaluation against gates with a base-model baseline, quantization to AWQ 4-bit, GGUF Q8_0 and GGUF Q4_K_M with every file evaluated, and publishing to four Hugging Face repos. Publishing refuses a model file that has no passing gate report.
- **Cloud runbook.** Scripts that set up a rented GPU server, run the whole pipeline in one command and package the results. The setup script checks each requirement and installs only what is missing, the NVIDIA driver and the CUDA toolkit included, so it works on a plain Ubuntu image and is safe to run again. A dry run checks the code paths on any machine, and a smoke run on the GPU server runs every step for real at small scale before the full run.
- **Repository files.** This changelog, CONTRIBUTING, SECURITY, issue and pull request templates, CI (ruff and pytest on Python 3.11 and 3.13), and `scripts/make_demo_gif.py`, which renders the README tour from a real run of the tool loop.

[Unreleased]: https://github.com/itssaeedyari/grounded-compliance-llm/commits/develop
