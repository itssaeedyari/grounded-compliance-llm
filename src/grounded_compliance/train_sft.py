# SPDX-License-Identifier: Apache-2.0
"""BF16 LoRA fine-tuning with loss on the assistant's turns only (tool calls and the final answer).

    python -m grounded_compliance.train_sft --config configs/lora_bf16.yaml --data-dir data/processed \\
        --output artifacts/lora_adapter

--dry-run trains a tiny randomly initialized model with the real tokenizer and chat template for one step and runs
one evaluation pass: it checks the code path in about a minute on a CPU, without downloading the base weights.
--max-steps stops the real model after a few optimizer steps; the first batch holds the longest example, so two
steps show whether the configured batch fits the GPU.

The system prompt and tool list come from the package, so training renders exactly what the runtime sends. Loss
masking needs a chat template that renders a conversation as an exact prefix of its continuation: the package's
template (assets/chat_template.jinja) does.
"""

import argparse
import json
import random
from pathlib import Path

import yaml

from .mcp_tools import CHAT_TEMPLATE, SYSTEM_PROMPT, openai_tools


def encode(tokenizer, messages: list[dict], tools: list[dict]) -> tuple[list[int], list[int]]:
    """Token ids and labels for one conversation; labels are -100 everywhere except the assistant's turns."""
    spans, prev = [], ""
    for i, m in enumerate(messages):
        text = tokenizer.apply_chat_template(messages[:i + 1], tools=tools, tokenize=False)
        if not text.startswith(prev):
            raise ValueError("This chat template does not render a conversation as a prefix of its continuation, "
                             "so assistant turns cannot be located; use a Mistral-family base model.")
        if m["role"] == "assistant":
            spans.append((len(prev), len(text)))
        prev = text
    enc = tokenizer(prev, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    labels = [t if any(a <= start < b for a, b in spans) else -100
              for t, (start, _) in zip(ids, enc["offset_mapping"], strict=True)]
    return ids, labels


def load_split(path: Path, tokenizer, max_len: int, limit: int | None = None) -> tuple[list[dict], int]:
    tools, rows, dropped = openai_tools(), [], 0
    for line in path.read_text(encoding="utf-8").splitlines()[:limit]:
        rec = json.loads(line)
        ids, labels = encode(tokenizer, [{"role": "system", "content": SYSTEM_PROMPT}] + rec["messages"], tools)
        if len(ids) > max_len:
            dropped += 1
            continue
        rows.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels})
    return rows, dropped


def tiny_model(tokenizer):
    from transformers import MistralConfig, MistralForCausalLM
    return MistralForCausalLM(MistralConfig(vocab_size=len(tokenizer), hidden_size=64, intermediate_size=128,
                                            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                            max_position_embeddings=16384))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, default=Path("configs/lora_bf16.yaml"))
    p.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    p.add_argument("--output", type=Path, default=Path("artifacts/lora_adapter"))
    p.add_argument("--base-model", help="Override base_model from the config.")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--max-steps", type=int, default=-1, help="Stop after this many optimizer steps (smoke run).")
    a = p.parse_args(argv)

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    base, t, lora = a.base_model or cfg["base_model"], cfg["train"], cfg["lora"]
    set_seed(cfg["seed"])
    random.seed(cfg["seed"])
    tokenizer = AutoTokenizer.from_pretrained(base)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.chat_template = CHAT_TEMPLATE  # saved with the adapter, then carried into the merged and GGUF files
    limit = 8 if a.dry_run else None
    train, dropped_train = load_split(a.data_dir / "train.jsonl", tokenizer, cfg["max_seq_len"], limit)
    val, dropped_val = load_split(a.data_dir / "val.jsonl", tokenizer, cfg["max_seq_len"], limit)
    print(f"train {len(train)} (dropped {dropped_train} over {cfg['max_seq_len']} tokens), "
          f"val {len(val)} (dropped {dropped_val})")

    gpu = torch.cuda.is_available()
    if a.dry_run:
        model = tiny_model(tokenizer)
    else:
        attn = cfg["attn_implementation"]
        if attn == "flash_attention_2":
            try:
                import flash_attn  # noqa: F401
            except ImportError:
                print("flash-attn is not installed: falling back to PyTorch SDPA attention (slower).")
                attn = "sdpa"
        model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, attn_implementation=attn)
    model = get_peft_model(model, LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                                             target_modules=lora["target_modules"], task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=str(a.output / "checkpoints"), seed=cfg["seed"], report_to="none",
        num_train_epochs=t["epochs"], max_steps=1 if a.dry_run else a.max_steps, learning_rate=t["learning_rate"],
        lr_scheduler_type=t["lr_scheduler"], warmup_steps=t["warmup_ratio"], weight_decay=t["weight_decay"],
        per_device_train_batch_size=1 if a.dry_run else t["per_device_train_batch_size"], per_device_eval_batch_size=8,
        gradient_accumulation_steps=1 if a.dry_run else t["gradient_accumulation_steps"],
        gradient_checkpointing=t["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False}, bf16=cfg["bf16"] and gpu and not a.dry_run,
        train_sampling_strategy="group_by_length", eval_strategy="epoch" if not a.dry_run else "no",
        save_strategy="no",
        logging_steps=1 if a.dry_run else 10, remove_unused_columns=False, dataloader_num_workers=2 if gpu else 0)
    trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=val or None,
                      data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, pad_to_multiple_of=8,
                                                           label_pad_token_id=-100))
    result = trainer.train()
    metrics = trainer.evaluate() if val else {}
    a.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(a.output)
    tokenizer.save_pretrained(a.output)
    summary = {"base_model": base, "dry_run": a.dry_run, "train_records": len(train), "val_records": len(val),
               "dropped_too_long": dropped_train + dropped_val, "train_loss": result.training_loss,
               "eval_loss": metrics.get("eval_loss"),
               "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1) if gpu else None,
               "log_history": trainer.state.log_history}
    (a.output / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "log_history"}, indent=2))


if __name__ == "__main__":
    main()
