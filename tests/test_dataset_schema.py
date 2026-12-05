# SPDX-License-Identifier: Apache-2.0
"""Dataset invariants: trace shape, canonical and grounded IDs, masked card numbers and secrets, no PCI DSS text,
answers without fixes or compliance claims, held-out test split, abstention share and determinism."""
import asyncio
import json
import re
from pathlib import Path

import pytest
from asvs_mcp.security import KNOWN_SECRETS, PAN_CANDIDATE, luhn_valid

from grounded_compliance.citation_guard import CANONICAL, check, extract_ids
from grounded_compliance.dataset_builder import build
from grounded_compliance.evaluate import COMPLIANCE_CLAIM, REMEDIATION
from grounded_compliance.mcp_tools import TOOLS, check_args, compact

from .conftest import LICENSED_PCI

PUBLIC_TEST_PANS = {"4111111111111111", "5555555555554444", "378282246310005"}
SPLITS = ("train", "val", "test")


def load(directory: Path) -> dict[str, list[dict]]:
    return {s: [json.loads(x) for x in (directory / f"{s}.jsonl").read_text(encoding="utf-8").splitlines()]
            for s in SPLITS}


@pytest.fixture(scope="module")
def data(dataset_dir) -> dict[str, list[dict]]:
    return load(dataset_dir)


def ok_results(rec: dict) -> list[str]:
    return [m["content"] for m in rec["messages"] if m["role"] == "tool" and not m["content"].startswith("Error")]


def pans(text: str) -> set[str]:
    text = re.sub(r"https?://\S+", " ", text)  # statute URLs such as .../0300-0140-0280-0090.html are not cards
    return {d for m in PAN_CANDIDATE.finditer(text) if luhn_valid(d := re.sub(r"\D", "", m.group(0)))
            and 13 <= len(d) <= 19}


def test_trace_shape(data):
    for split, recs in data.items():
        for rec in recs:
            m = rec["messages"]
            assert [x["role"] for x in m[:2]] == ["user", "assistant"] and m[-1]["role"] == "assistant", rec["id"]
            calls = m[1]["tool_calls"]
            assert [x["role"] for x in m[2:-1]] == ["tool"] * len(calls), rec["id"]
            for i, (call, result) in enumerate(zip(calls, m[2:-1], strict=True)):
                assert call["id"] == result["tool_call_id"] == f"call{i:05d}"
                assert re.fullmatch(r"[A-Za-z0-9]{9}", call["id"])
                tool = TOOLS[call["function"]["name"]]
                assert check_args(tool, call["function"]["arguments"]) is None, rec["id"]
            assert m[-1]["content"].strip() and "tool_calls" not in m[-1]
            if split == "test":
                assert rec["question"] and rec["expected_tools"]


def test_answers_cite_only_canonical_grounded_ids(data):
    for recs in data.values():
        for rec in recs:
            answer = rec["messages"][-1]["content"]
            assert check(answer, ok_results(rec))["passed"], rec["id"]
            assert all(CANONICAL.match(i) for i in extract_ids(answer)), rec["id"]


def test_abstentions_cite_nothing(data):
    for recs in data.values():
        for rec in recs:
            if not any(extract_ids(r) for r in ok_results(rec)):
                assert not extract_ids(rec["messages"][-1]["content"]), rec["id"]


def test_answers_give_no_fixes_and_never_claim_compliance(data):
    for recs in data.values():
        for rec in recs:
            answer = rec["messages"][-1]["content"]
            assert not COMPLIANCE_CLAIM.search(answer) and not REMEDIATION.search(answer), rec["id"]
            for result in ok_results(rec):
                for fix in re.findall(r'"remediation_step":"([^"]+)"', result):
                    assert fix not in answer, rec["id"]


def test_tool_results_are_compact_json(data):
    for recs in data.values():
        for rec in recs:
            for result in ok_results(rec):
                assert result == compact(result), rec["id"]


def test_card_numbers_and_secrets_are_masked(data):
    for recs in data.values():
        for rec in recs:
            raw = rec.get("content") or ""
            trace = json.dumps(rec["messages"], ensure_ascii=False)
            assert not pans(trace), rec["id"]
            assert pans(raw) <= PUBLIC_TEST_PANS, rec["id"]  # test inputs re-run the scanners, so they keep test PANs
            for name, pattern, _ in KNOWN_SECRETS:
                assert not pattern.search(trace + raw), f"{rec['id']}: {name}"


def test_pci_lookups_carry_no_text(data):
    for recs in data.values():
        for rec in recs:
            for call, result in zip(rec["messages"][1]["tool_calls"], rec["messages"][2:-1], strict=True):
                if call["function"]["name"] == "search_pci_controls" and not result["content"].startswith("Error"):
                    strings = re.findall(r'"((?:[^"\\]|\\.)*)"', result["content"])
                    assert all(len(s.split()) <= 3 or CANONICAL.match(s) for s in strings), rec["id"]


@pytest.mark.skipif(not LICENSED_PCI, reason="set PCI_DSS_DATA_PATH to a licensed "
                    "PCI DSS dataset to check that none of its text is in the training data")
def test_no_licensed_pci_text(data):
    def strings(x):
        if isinstance(x, dict):
            return [s for v in x.values() for s in strings(v)]
        if isinstance(x, list):
            return [s for v in x for s in strings(v)]
        return [x] if isinstance(x, str) else []
    shingles = set()
    for s in strings(json.loads(Path(LICENSED_PCI).read_text(encoding="utf-8"))):
        words = s.lower().split()
        shingles |= {" ".join(words[i:i + 8]) for i in range(len(words) - 7)}
    for recs in data.values():
        for rec in recs:
            words = json.dumps(rec, ensure_ascii=False).lower().replace("\\n", " ").split()
            hits = {" ".join(words[i:i + 8]) for i in range(len(words) - 7)} & shingles
            assert not hits, f"{rec['id']}: {sorted(hits)[:2]}"


def test_test_split_is_held_out(data):
    prompts = {s: {r["messages"][0]["content"] for r in recs} for s, recs in data.items()}
    assert not prompts["test"] & (prompts["train"] | prompts["val"])
    # Train and val may share a question asked once with and once without a PCI DSS dataset; never a whole trace.
    traces = {s: {(r["messages"][0]["content"], r["messages"][-1]["content"]) for r in recs}
              for s, recs in data.items()}
    assert not traces["train"] & traces["val"]


def test_abstention_share(data):
    for split, recs in data.items():
        if len(recs) >= 200:  # small builds are too noisy for a share
            share = sum(r["category"] == "abstention" for r in recs) / len(recs)
            assert 0.15 <= share <= 0.20, f"{split}: {share:.3f}"


def test_build_is_deterministic(small_dataset, tmp_path):
    asyncio.run(build(seed=7, samples=60, out=tmp_path))
    for name in [f"{s}.jsonl" for s in SPLITS] + ["manifest.json"]:
        assert (tmp_path / name).read_bytes() == (small_dataset / name).read_bytes(), name
