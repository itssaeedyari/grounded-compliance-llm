# SPDX-License-Identifier: Apache-2.0
"""Merge the LoRA adapter into the base model, then build GGUF Q4_K_M and Q8_0 (llama.cpp) and AWQ 4-bit
(llm-compressor) from the merged BF16 weights.

    python scripts/quantize_all.py --adapter artifacts/lora_adapter --out artifacts
    python scripts/quantize_all.py --steps awq        # re-run one step on a rented box

Needs the train and quant extras and llama.cpp in /opt/llama.cpp (scripts/cloud_bootstrap.sh). --dry-run prints the
plan and checks the tools are present without touching any weights.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

from grounded_compliance.mcp_tools import CHAT_TEMPLATE

LLAMA_CPP = Path(os.environ.get("LLAMA_CPP_DIR", "/opt/llama.cpp"))
GGUF_TYPES = ("Q4_K_M", "Q8_0")
CALIBRATION_SAMPLES = 256


def run(cmd: list[str], dry: bool) -> None:
    print("+", " ".join(map(str, cmd)), flush=True)
    if not dry:
        subprocess.run(cmd, check=True)


def merge(base: str, adapter: Path, out: Path) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16,
                                                 device_map="cuda" if torch.cuda.is_available() else "cpu")
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.save_pretrained(out, max_shard_size="5GB")
    AutoTokenizer.from_pretrained(adapter).save_pretrained(out)


def gguf_chat_template(path: Path) -> str | None:
    from gguf import GGUFReader
    field = GGUFReader(path).fields.get("tokenizer.chat_template")
    return bytes(field.parts[field.data[0]]).decode("utf-8") if field else None


def gguf(merged: Path, out: Path, name: str, dry: bool) -> None:
    out.mkdir(parents=True, exist_ok=True)
    f16 = out / f"{name}-f16.gguf"
    run([sys.executable, LLAMA_CPP / "convert_hf_to_gguf.py", merged, "--outtype", "f16", "--outfile", f16], dry)
    if not dry and gguf_chat_template(f16) != CHAT_TEMPLATE:
        sys.exit(f"{f16} does not carry the package's chat template, so llama-server --jinja would render prompts "
                 "unlike training. Check that merged_bf16 has it and that llama.cpp's converter reads it.")
    for qtype in GGUF_TYPES:
        run([LLAMA_CPP / "build" / "bin" / "llama-quantize", f16, out / f"{name}-{qtype.lower()}.gguf", qtype], dry)
    if not dry:
        f16.unlink()  # 14.5 GB intermediate; the 200 GB disk needs the room


def awq(merged: Path, out: Path, calibration: Path, samples: int) -> None:
    from datasets import Dataset
    from llmcompressor import oneshot
    from llmcompressor.modifiers.awq import AWQModifier
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from grounded_compliance.train_sft import load_split

    tokenizer = AutoTokenizer.from_pretrained(merged)
    model = AutoModelForCausalLM.from_pretrained(merged, dtype="auto")
    # Calibrate on the model's own traffic: tool calls, compact JSON results and grounded answers.
    rows, _ = load_split(calibration, tokenizer, max_len=2048, limit=samples * 2)
    ds = Dataset.from_list([{k: r[k] for k in ("input_ids", "attention_mask")} for r in rows[:samples]])
    oneshot(model=model, dataset=ds, max_seq_length=2048, num_calibration_samples=len(ds),
            recipe=[AWQModifier(ignore=["lm_head"], scheme="W4A16_ASYM", targets=["Linear"])])
    model.save_pretrained(out, save_compressed=True)
    tokenizer.save_pretrained(out)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, default=Path("configs/lora_bf16.yaml"))
    p.add_argument("--adapter", type=Path, default=Path("artifacts/lora_adapter"))
    p.add_argument("--out", type=Path, default=Path("artifacts"))
    p.add_argument("--calibration", type=Path, default=Path("data/processed/train.jsonl"))
    p.add_argument("--calibration-samples", type=int, default=CALIBRATION_SAMPLES)
    p.add_argument("--steps", nargs="+", choices=["merge", "gguf", "awq"], default=["merge", "gguf", "awq"])
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    base = json.loads((a.adapter / "adapter_config.json").read_text())["base_model_name_or_path"] \
        if (a.adapter / "adapter_config.json").exists() else cfg["base_model"]
    name = cfg["hub"]["repo"].split("/")[-1]
    merged, gguf_dir, awq_dir = a.out / "merged_bf16", a.out / "gguf", a.out / "awq_4bit"

    missing = [str(x) for x in (LLAMA_CPP / "convert_hf_to_gguf.py", LLAMA_CPP / "build/bin/llama-quantize")
               if "gguf" in a.steps and not x.exists()]
    print(json.dumps({"base_model": base, "adapter": str(a.adapter), "steps": a.steps, "merged": str(merged),
                      "gguf": [str(gguf_dir / f"{name}-{q.lower()}.gguf") for q in GGUF_TYPES],
                      "awq": str(awq_dir), "missing_tools": missing}, indent=2))
    if a.dry_run:
        if "gguf" in a.steps:
            gguf(merged, gguf_dir, name, dry=True)
        return
    if missing:
        sys.exit(f"llama.cpp tools not found: {missing}. Run scripts/cloud_bootstrap.sh or set LLAMA_CPP_DIR.")
    if "merge" in a.steps:
        shutil.rmtree(merged, ignore_errors=True)
        merge(base, a.adapter, merged)
    if "gguf" in a.steps:
        gguf(merged, gguf_dir, name, dry=False)
    if "awq" in a.steps:
        shutil.rmtree(awq_dir, ignore_errors=True)
        awq(merged, awq_dir, a.calibration, a.calibration_samples)


if __name__ == "__main__":
    main()
