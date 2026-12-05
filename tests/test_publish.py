# SPDX-License-Identifier: Apache-2.0
"""Publishing refuses every model file that has no passing gate report of its own."""
import json

from grounded_compliance.publish_hf import ungated


def test_files_without_a_passing_gate_report_are_not_published(tmp_path):
    for folder in ("lora_adapter", "merged_bf16", "gguf"):
        (tmp_path / folder).mkdir()
    for quant in ("q4_k_m", "q8_0"):
        (tmp_path / "gguf" / f"model-{quant}.gguf").write_bytes(b"x")
    for report, passed in (("eval_bf16.json", True), ("eval_merged.json", True), ("eval_q8_0.json", False)):
        (tmp_path / report).write_text(json.dumps({"gate": {"passed": passed}}))
    # Q4_K_M has no report and Q8_0 failed its gate; AWQ was not built, so nothing is asked of it.
    assert ungated(tmp_path) == ["gguf/model-q4_k_m.gguf (eval_q4_k_m.json)", "gguf/model-q8_0.gguf (eval_q8_0.json)"]
    (tmp_path / "eval_q8_0.json").write_text(json.dumps({"gate": {"passed": True}}))
    (tmp_path / "eval_q4_k_m.json").write_text(json.dumps({"gate": {"passed": True}}))
    assert ungated(tmp_path) == []
