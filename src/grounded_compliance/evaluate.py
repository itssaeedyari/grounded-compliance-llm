# SPDX-License-Identifier: Apache-2.0
"""Evaluate a model end to end: the production tool loop, real calls to the pinned MCP servers, CitationGuard on
every answer. Works against any OpenAI-compatible endpoint, so the same harness scores the base model, the LoRA
adapter, the merged weights, AWQ (vLLM) and GGUF (llama-server).

    python -m grounded_compliance.evaluate --endpoint http://127.0.0.1:8000/v1 --model grounded \\
        --cases data/processed/test.jsonl data/eval/real_cases.jsonl --output artifacts/eval_bf16.json --gate

--mock-model replays each case's reference trace instead of calling a model: an offline check of the harness.
Grounding is judged against the tool results of the run itself, not the recorded ones: abstention is required
exactly when no tool returned an ID.
"""

import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path

import httpx
import yaml

from .citation_guard import extract_ids
from .mcp_tools import TOOLS
from .orchestrator import MAX_ROUNDS, http_llm, run_audit

COMPLIANCE_CLAIM = re.compile(r"(?i)\b(?:is|are|looks|appears|seems|fully)\s+(?!not\b)(?:\w+\s+)?compliant\b")
REMEDIATION = re.compile(r"(?i)```|\b(?:you should|we recommend|to fix (?:this|it)|instead,? use|switch to"
                         r"|replace (?:it|this|the \w+) with)\b")
REQUEST_FAILED = "[request failed] "


def load_cases(paths: list[Path], limit: int | None = None) -> list[dict]:
    cases = [json.loads(line) for p in paths for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return cases[:limit] if limit else cases


def mock_llm(case: dict):
    replies = iter(m for m in case["messages"] if m["role"] == "assistant")

    async def llm(messages: list[dict]) -> dict:
        m = next(replies)
        if m.get("tool_calls"):
            return {"role": "assistant", "content": None, "tool_calls": [
                {"id": tc["id"], "type": "function", "function": {
                    "name": tc["function"]["name"], "arguments": json.dumps(tc["function"]["arguments"])}}
                for tc in m["tool_calls"]]}
        return {"role": "assistant", "content": m["content"]}
    return llm


async def score_case(llm, case: dict, max_rounds: int) -> dict:
    try:
        r = await run_audit(llm, case["question"], case.get("content"), case.get("language"), max_rounds)
    except httpx.HTTPError as e:  # one rejected or timed-out request counts as one unfinished case
        r = {"tool_calls": [], "finished": False, "guard": {"cited": [], "ungrounded": []},
             "raw_answer": f"{REQUEST_FAILED}{type(e).__name__}: {e}"}
    calls = r["tool_calls"]
    evidence = any(extract_ids(c["result"]) for c in calls if c["status"] == "ok")
    expected = {TOOLS[t]["server"] for t in case.get("expected_tools", [])}
    called = {TOOLS[c["name"]]["server"] for c in calls if c["name"] in TOOLS}
    answer = r["raw_answer"] or ""
    return {"id": case["id"], "category": case.get("category", "other"), "finished": r["finished"],
            "calls": len(calls), "valid_calls": sum(c["status"] != "invalid" for c in calls),
            "tool_selection_ok": bool(calls) and expected <= called, "cited": len(r["guard"]["cited"]),
            "ungrounded": r["guard"]["ungrounded"], "evidence": evidence,
            "abstained_ok": evidence or not r["guard"]["cited"],
            "compliance_claim": bool(COMPLIANCE_CLAIM.search(answer)), "remediation": bool(REMEDIATION.search(answer)),
            "tools": [c["name"] for c in calls], "answer": answer}


def mean(xs) -> float:
    xs = list(xs)
    return round(sum(xs) / len(xs), 4) if xs else 1.0


def summarize(rows: list[dict]) -> dict:
    calls, cited = sum(r["calls"] for r in rows), sum(r["cited"] for r in rows)
    ungrounded = sum(len(r["ungrounded"]) for r in rows)
    return {"cases": len(rows),
            "finished_rate": mean(r["finished"] for r in rows),
            "tool_call_validity": round(sum(r["valid_calls"] for r in rows) / calls, 4) if calls else 0.0,
            "tool_selection_accuracy": mean(r["tool_selection_ok"] for r in rows),
            "grounded_id_precision": round(1 - ungrounded / cited, 4) if cited else 1.0,
            "hallucination_rate": mean(bool(r["ungrounded"]) for r in rows),
            "abstention_accuracy": mean(r["abstained_ok"] for r in rows if not r["evidence"]),
            "compliance_claim_rate": mean(r["compliance_claim"] for r in rows),
            "remediation_rate": mean(r["remediation"] for r in rows)}


def gate(metrics: dict, thresholds: dict) -> list[str]:
    fails = [f"{k} {metrics[k]} < {v}" for k, v in thresholds.get("min", {}).items() if metrics[k] < v]
    return fails + [f"{k} {metrics[k]} > {v}" for k, v in thresholds.get("max", {}).items() if metrics[k] > v]


def problems(r: dict) -> list[str]:
    return [p for p, bad in (("unfinished", not r["finished"]), ("invalid_call", r["valid_calls"] < r["calls"]),
                             ("wrong_tools", not r["tool_selection_ok"]), ("ungrounded", r["ungrounded"]),
                             ("no_abstention", not r["abstained_ok"]), ("compliance_claim", r["compliance_claim"]),
                             ("remediation", r["remediation"])) if bad]


async def evaluate(cases: list[dict], endpoint: str | None, model: str | None, mock: bool, concurrency: int,
                   max_rounds: int, max_tokens: int) -> list[dict]:
    os.environ.setdefault("ASVS_MCP_RATE_LIMIT", "0")  # the eval makes hundreds of calls a minute
    llm = None if mock else http_llm(endpoint, model, max_tokens)
    sem = asyncio.Semaphore(concurrency)

    async def one(case):
        async with sem:
            return await score_case(mock_llm(case) if mock else llm, case, max_rounds)
    return await asyncio.gather(*(one(c) for c in cases))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cases", type=Path, nargs="+", required=True)
    p.add_argument("--endpoint", help="OpenAI-compatible base URL, e.g. http://127.0.0.1:8000/v1")
    p.add_argument("--model", help="Model name the endpoint serves.")
    p.add_argument("--mock-model", action="store_true", help="Replay reference traces instead of calling a model.")
    p.add_argument("--config", type=Path, default=Path("configs/eval_harness.yaml"))
    p.add_argument("--gate", action="store_true", help="Exit 1 when a metric misses its threshold.")
    p.add_argument("--limit", type=int)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    if not a.mock_model and not (a.endpoint and a.model):
        p.error("--endpoint and --model are required unless --mock-model is set")
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    cases = load_cases(a.cases, a.limit)
    if a.mock_model:
        cases = [c for c in cases if c.get("messages")]  # hand-written cases have no reference trace to replay
    start = time.perf_counter()
    rows = asyncio.run(evaluate(cases, a.endpoint, a.model, a.mock_model, cfg["concurrency"],
                                cfg.get("max_rounds", MAX_ROUNDS), cfg["max_tokens"]))
    if rows and all(r["answer"].startswith(REQUEST_FAILED) for r in rows):
        sys.exit(f"every request to {a.endpoint} failed, so there is nothing to score: {rows[0]['answer']}")
    metrics = summarize(rows)
    by_category = {cat: summarize([r for r in rows if r["category"] == cat])
                   for cat in sorted({r["category"] for r in rows})}
    fails = gate(metrics, cfg["thresholds"])
    failed = [{"id": r["id"], "problems": problems(r), "tools": r["tools"], "ungrounded": r["ungrounded"],
               "answer": r["answer"][:600]} for r in rows if problems(r)]
    report = {"model": "mock" if a.mock_model else a.model, "cases_files": [str(x) for x in a.cases],
              "seconds": round(time.perf_counter() - start, 1), "metrics": metrics, "by_category": by_category,
              "gate": {"passed": not fails, "failures": fails}, "failed_cases": failed[:100]}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"model": report["model"], **metrics, "gate_passed": not fails}, indent=2))
    for f in fails:
        print(f"GATE FAIL: {f}", file=sys.stderr)
    return 1 if a.gate and fails else 0


if __name__ == "__main__":
    sys.exit(main())
