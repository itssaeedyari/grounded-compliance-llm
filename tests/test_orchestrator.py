# SPDX-License-Identifier: Apache-2.0
import asyncio
import json

from grounded_compliance import evaluate, orchestrator
from grounded_compliance.citation_guard import REMOVED
from grounded_compliance.orchestrator import run_audit


def scripted(*replies, seen=None):
    """A fake model: each call returns the next reply; tool calls are given as (name, args) pairs."""
    it = iter(replies)

    async def llm(messages):
        if seen is not None:
            seen.append(json.loads(json.dumps(messages)))
        r = next(it)
        if isinstance(r, list):
            return {"role": "assistant", "content": None, "tool_calls": [
                {"id": "x", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}} for n, a in r]}
        return {"role": "assistant", "content": r}
    return llm


def test_grounded_answer_passes():
    llm = scripted([("get_asvs_requirement", {"requirement_id": "V6.2.1"})], "ASVS-5.0.0:V6.2.1 needs 8 characters.")
    r = asyncio.run(run_audit(llm, "Password length?"))
    assert r["finished"] and r["guard"]["passed"] and r["answer"] == "ASVS-5.0.0:V6.2.1 needs 8 characters."


def test_hallucinated_id_is_removed_and_reported():
    llm = scripted([("get_asvs_requirement", {"requirement_id": "V6.2.1"})], "ASVS-5.0.0:V6.2.1 and ASVS-5.0.0:V2.1.9.")
    r = asyncio.run(run_audit(llm, "Password length?"))
    assert r["guard"]["ungrounded"] == ["ASVS-5.0.0:V2.1.9"]
    assert r["answer"] == f"ASVS-5.0.0:V6.2.1 and {REMOVED}." and "V2.1.9" in r["raw_answer"]


def test_invalid_call_is_reported_back_to_the_model():
    seen = []
    llm = scripted([("no_such_tool", {})], "I could not look that up.", seen=seen)
    r = asyncio.run(run_audit(llm, "Anything?"))
    assert r["tool_calls"][0]["status"] == "invalid"
    assert seen[1][-1] == {"role": "tool", "tool_call_id": "call00000",
                           "content": "Error: unknown tool 'no_such_tool'."}


def test_scanners_get_raw_code_and_the_prompt_gets_it_masked():
    seen = []
    code = 'card = "4111111111111111"\n'
    llm = scripted([("scan_code_snippet_for_pci", {"language": "python"})], "Done.", seen=seen)
    r = asyncio.run(run_audit(llm, "PCI check?", code, "python"))
    assert "PCI-DSS-4.0.1:3.5.1" in r["tool_calls"][0]["result"]  # the scanner saw the real number
    prompt = json.dumps(seen)
    assert "4111111111111111" not in prompt and "411111******1111" in prompt


def test_endless_tool_calls_stop_unfinished():
    call = [("search_asvs_requirements", {"query": "csrf"})]
    r = asyncio.run(run_audit(scripted(call, call, call), "CSRF?", max_rounds=3))
    assert not r["finished"] and len(r["tool_calls"]) == 3


def test_mock_evaluation_passes_the_gate(small_dataset, tmp_path):
    out = tmp_path / "eval.json"
    assert evaluate.main(["--mock-model", "--cases", str(small_dataset / "test.jsonl"), "--gate",
                          "--output", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["gate"]["passed"] and report["metrics"]["hallucination_rate"] == 0.0


def test_evaluation_catches_a_hallucinating_model(small_dataset, monkeypatch, tmp_path):
    def liar(case):
        replies = iter([m for m in case["messages"] if m["role"] == "assistant"][:-1] +
                       [{"role": "assistant", "content": "See ASVS-5.0.0:V99.9.9."}])
        async def llm(messages):
            m = next(replies)
            if m.get("tool_calls"):
                return {"role": "assistant", "content": None, "tool_calls": [
                    {"id": t["id"], "type": "function", "function": {"name": t["function"]["name"],
                     "arguments": json.dumps(t["function"]["arguments"])}} for t in m["tool_calls"]]}
            return m
        return llm
    monkeypatch.setattr(evaluate, "mock_llm", liar)
    out = tmp_path / "eval.json"
    assert evaluate.main(["--mock-model", "--cases", str(small_dataset / "test.jsonl"), "--gate",
                          "--output", str(out)]) == 1
    assert json.loads(out.read_text())["metrics"]["hallucination_rate"] == 1.0


def test_a_failed_request_is_one_unfinished_case():
    import httpx

    async def down(messages):
        raise httpx.ConnectError("connection refused")
    row = asyncio.run(evaluate.score_case(down, {"id": "x", "question": "CSRF?"}, 3))
    assert not row["finished"] and row["answer"].startswith(evaluate.REQUEST_FAILED)
    assert "unfinished" in evaluate.problems(row) and evaluate.summarize([row])["finished_rate"] == 0.0


def test_audit_api(monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.setattr(orchestrator, "http_llm", lambda *a, **k: scripted(
        [("search_asvs_requirements", {"query": "sourdough starter"})], "No requirement matched, so I cite none."))
    client = TestClient(orchestrator.create_app())
    assert client.get("/healthz").json() == {"status": "ok"}
    r = client.post("/audit", json={"question": "Which ASVS requirement covers sourdough starter?"}).json()
    assert r["guard"]["passed"] and r["tool_calls"][0]["status"] == "ok" and "result" not in r["tool_calls"][0]
    assert client.post("/audit", json={"question": ""}).status_code == 422


def test_parse_mistral_output():
    from grounded_compliance.orchestrator import parse_mistral_output
    msg = parse_mistral_output('[TOOL_CALLS] [{"name": "search_asvs_requirements", "arguments": {"query": "csrf"}, '
                               '"id": "call00000"}]</s>')
    assert msg["tool_calls"][0]["function"] == {"name": "search_asvs_requirements", "arguments": '{"query": "csrf"}'}
    assert parse_mistral_output(" ASVS-5.0.0:V3.5.1 applies.</s>") == {"role": "assistant",
                                                                       "content": "ASVS-5.0.0:V3.5.1 applies."}
