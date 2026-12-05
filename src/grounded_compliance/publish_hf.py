# SPDX-License-Identifier: Apache-2.0
"""Publish the model files to four Hugging Face repos, the usual layout for one model:

    <repo>        merged BF16 safetensors, the model card, every evaluation report   (vLLM, Transformers)
    <repo>-LoRA   the LoRA adapter and its training summary                          (PEFT, vLLM --enable-lora)
    <repo>-AWQ    AWQ 4-bit                                                          (vLLM, TGI)
    <repo>-GGUF   Q4_K_M and Q8_0                                                     (llama.cpp, Ollama, LM Studio)

    HF_TOKEN=... python -m grounded_compliance.publish_hf --artifacts artifacts [--dry-run] [--private]

The model card's evaluation table is filled from the artifacts' eval_*.json reports. Uploads use
upload_large_folder, which resumes after a dropped connection: re-run the same command. The token is read from the
HF_TOKEN environment variable only.
"""

import argparse
import json
import os
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
EVALS = [("eval_baseline.json", "Base model + same prompt and tools"), ("eval_bf16.json", "Fine-tuned (LoRA on BF16)"),
         ("eval_merged.json", "Merged BF16"), ("eval_awq.json", "AWQ 4-bit"), ("eval_q8_0.json", "GGUF Q8_0"),
         ("eval_q4_k_m.json", "GGUF Q4_K_M")]
METRICS = ["tool_call_validity", "tool_selection_accuracy", "grounded_id_precision", "hallucination_rate",
           "abstention_accuracy", "compliance_claim_rate"]
START, END = "<!-- eval:start -->", "<!-- eval:end -->"
GATED = {"lora_adapter": "eval_bf16.json", "merged_bf16": "eval_merged.json", "awq_4bit": "eval_awq.json"}


def ungated(artifacts: Path) -> list[str]:
    """Model files on disk without a passing gate report of their own: these must not be published."""
    need = {d: report for d, report in GATED.items() if (artifacts / d).exists()}
    need |= {f"gguf/{g.name}": f"eval_{g.stem.rsplit('-', 1)[-1]}.json" for g in (artifacts / "gguf").glob("*.gguf")}
    return [f"{what} ({report})" for what, report in sorted(need.items()) if not (
        (artifacts / report).exists() and json.loads((artifacts / report).read_text())["gate"]["passed"])]


def eval_table(artifacts: Path) -> str:
    rows = [(label, json.loads((artifacts / f).read_text())["metrics"]) for f, label in EVALS
            if (artifacts / f).exists()]
    if not rows:
        return "_Not measured yet: the table is filled from the pipeline's evaluation reports at publish time._"
    head = "| Model | " + " | ".join(m.replace("_", " ") for m in METRICS) + " |"
    lines = [head, "|---" * (len(METRICS) + 1) + "|"]
    lines += ["| " + label + " | " + " | ".join(f"{m[k]:.3f}" for k in METRICS) + " |" for label, m in rows]
    cases = rows[-1][1]["cases"]
    return "\n".join(lines) + f"\n\nMeasured on {cases} held-out cases (`data/processed/test.jsonl` and " \
                              "`data/eval/real_cases.jsonl`), before CitationGuard."


def card(repo: str, base: str, relation: str, library: str, extra_tags: list[str], body: str) -> str:
    meta = {"language": ["en"], "license": "apache-2.0", "base_model": base, "base_model_relation": relation,
            "library_name": library, "pipeline_tag": "text-generation",
            "tags": ["compliance", "mcp", "tool-use", "pci-dss", "owasp-asvs", "privacy", *extra_tags]}
    return f"---\n{yaml.safe_dump(meta, sort_keys=False)}---\n\n# {repo.split('/')[-1]}\n\n{body}\n"


def stage(folder: Path, files: dict[str, Path | str]) -> Path:
    """Hard links (or copies across filesystems) of each file under its path in the repo, plus generated text.
    folder/.cache holds upload_large_folder's resume state, so it is kept between runs."""
    for old in tree(folder).values():
        old.unlink()
    for name, src in files.items():
        dst = folder / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(src, str):
            dst.write_text(src, encoding="utf-8")
            continue
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    return folder


def tree(folder: Path, prefix: str = "") -> dict[str, Path]:
    return {prefix + str(p.relative_to(folder)): p for p in sorted(folder.rglob("*"))
            if p.is_file() and ".cache" not in p.parts}


def plan(artifacts: Path, repo: str, base: str) -> dict[str, dict[str, Path | str]]:
    table = eval_table(artifacts)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    readme = readme[:readme.index(START) + len(START)] + "\n" + table + "\n" + readme[readme.index(END):]
    evals = {f"eval/{f}": artifacts / f for f, _ in EVALS if (artifacts / f).exists()}
    see = f"Model card, evaluation and usage: [{repo}](https://huggingface.co/{repo})."
    repos = {repo: {**tree(artifacts / "merged_bf16"), **evals, "README.md": readme}}
    if (artifacts / "lora_adapter").exists():
        repos[f"{repo}-LoRA"] = {**{k: v for k, v in tree(artifacts / "lora_adapter").items()
                                    if not k.startswith("checkpoints/")},
                                 "README.md": card(f"{repo}-LoRA", base, "adapter", "peft", ["lora"],
                                                   f"LoRA adapter (r=32) for `{base}`. {see}")}
    if (artifacts / "awq_4bit").exists():
        repos[f"{repo}-AWQ"] = {**tree(artifacts / "awq_4bit"), "README.md": card(
            f"{repo}-AWQ", repo, "quantized", "transformers", ["awq", "4-bit"],
            f"AWQ 4-bit (W4A16) for vLLM on a 6-8 GB Ampere or newer GPU:\n\n```bash\nvllm serve {repo}-AWQ "
            "--max-model-len 8192 --enable-auto-tool-choice --tool-call-parser mistral\n```\n\n" + see)}
    if (artifacts / "gguf").exists():
        repos[f"{repo}-GGUF"] = {**tree(artifacts / "gguf"), "Modelfile": ROOT / "deploy" / "Modelfile",
                                 "README.md": card(
            f"{repo}-GGUF", repo, "quantized", "gguf", ["gguf", "llama.cpp", "ollama"],
            "Q4_K_M (default, 8 GB RAM) and Q8_0 (16 GB RAM, near-lossless) for llama.cpp and Ollama:\n\n```bash\n"
            f"llama-server -hf {repo}-GGUF:Q4_K_M --jinja -c 8192 --temp 0\nollama run hf.co/{repo}-GGUF:Q4_K_M"
            "\n```\n\nUse it through `grounded-compliance` so tool calls reach the MCP servers and CitationGuard "
            f"checks every answer. {see}")}
    return repos


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "lora_bf16.yaml")
    p.add_argument("--private", action="store_true", help="Create new repos as private.")
    p.add_argument("--dry-run", action="store_true", help="Stage the repos and print the plan; upload nothing.")
    a = p.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    repos = plan(a.artifacts, cfg["hub"]["repo"], cfg["base_model"])
    staged = {r: stage(a.artifacts / "hub" / r.split("/")[-1], files) for r, files in repos.items()}
    for r, folder in staged.items():
        size = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
        print(f"{r}: {len(list(folder.rglob('*.*')))} files, {size / 1e9:.2f} GB staged in {folder}")
    if a.dry_run:
        return
    if bad := ungated(a.artifacts):
        raise SystemExit("Not published: no passing gate report for " + ", ".join(bad) + ". Run the pipeline's "
                         "evaluation for these files, or remove a file you do not want to publish.")
    from huggingface_hub import HfApi
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("Set HF_TOKEN (a write token) in the environment.")
    api = HfApi(token=token)
    for r, folder in staged.items():
        api.create_repo(r, repo_type="model", private=a.private, exist_ok=True)
        api.upload_large_folder(repo_id=r, repo_type="model", folder_path=folder)
        print(f"uploaded https://huggingface.co/{r}")


if __name__ == "__main__":
    main()
