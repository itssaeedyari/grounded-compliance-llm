# SPDX-License-Identifier: Apache-2.0
"""The tool loop: question -> model tool calls -> MCP results -> answer -> CitationGuard.

One loop serves the audit API, the `grounded-compliance ask` command and the evaluator. The model can be any
OpenAI-compatible endpoint: vLLM, llama.cpp's llama-server or Ollama."""

import argparse
import asyncio
import json
import logging
import os
import sys
import time

import httpx

from .citation_guard import check, mask, redact
from .mcp_tools import CHAT_TEMPLATE, SYSTEM_PROMPT, call_tool, openai_tools

log = logging.getLogger("grounded_compliance")
MAX_ROUNDS = 3


def user_message(question: str, content: str | None = None, language: str | None = None) -> str:
    """The prompt sees submitted content with card numbers and secrets masked; the scan tools get it unmasked."""
    return f"{question}\n\n```{language or ''}\n{mask(content)}\n```" if content else question


def call_id(n: int) -> str:
    return f"call{n:05d}"  # Mistral's chat template requires 9 alphanumeric characters


async def run_audit(llm, question: str, content: str | None = None, language: str | None = None,
                    max_rounds: int = MAX_ROUNDS) -> dict:
    """llm: async callable taking the message list and returning an OpenAI-style assistant message."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message(question, content, language)}]
    calls, results, answer = [], [], None
    for _ in range(max_rounds):
        reply = await llm(messages)
        tool_calls = reply.get("tool_calls") or []
        if not tool_calls:
            answer = reply.get("content") or ""
            break
        for tc in tool_calls:
            tc["id"] = call_id(len(calls))
            fn = tc.get("function") or {}
            name, raw = fn.get("name", ""), fn.get("arguments", "{}")
            try:
                args = json.loads(raw) if isinstance(raw, str) else raw
            except ValueError:
                args = None
            text, status = await call_tool(name, args, content)
            calls.append({"id": tc["id"], "name": name, "arguments": args, "status": status, "result": text})
        messages.append({"role": "assistant", "content": None, "tool_calls": tool_calls})
        messages += [{"role": "tool", "tool_call_id": c["id"], "content": c["result"]}
                     for c in calls[-len(tool_calls):]]
        results += [c["result"] for c in calls[-len(tool_calls):] if c["status"] == "ok"]
    guard = check(answer or "", results)
    return {"answer": redact(answer or "", guard["ungrounded"]), "raw_answer": answer, "tool_calls": calls,
            "guard": guard, "finished": answer is not None}


def http_llm(base_url: str, model: str, max_tokens: int = 1024, timeout: float = 600):
    client = httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=timeout)
    tools = openai_tools()

    async def llm(messages: list[dict]) -> dict:
        r = await client.post("/chat/completions", json={"model": model, "messages": messages, "tools": tools,
                                                          "temperature": 0, "max_tokens": max_tokens})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]
    return llm


def parse_mistral_output(text: str, eos: str = "</s>") -> dict:
    """A raw Mistral generation as an OpenAI-style assistant message: [TOOL_CALLS] [...] becomes tool_calls."""
    text = text.strip().removesuffix(eos).strip()
    if not text.startswith("[TOOL_CALLS]"):
        return {"role": "assistant", "content": text}
    calls = json.loads(text.removeprefix("[TOOL_CALLS]"))
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": c.get("id", "x"), "type": "function",
         "function": {"name": c["name"], "arguments": json.dumps(c.get("arguments", {}))}} for c in calls]}


def transformers_llm(model_id: str, max_new_tokens: int = 1024):
    """Run the model in-process with Transformers instead of behind a server (needs the train extra)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.chat_template = CHAT_TEMPLATE
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")
    tools = openai_tools()

    async def llm(messages: list[dict]) -> dict:
        # The chat template wants tool-call arguments as objects; the OpenAI wire format carries JSON strings.
        msgs = [{**m, "tool_calls": [{**tc, "function": {**tc["function"],
                                                         "arguments": json.loads(tc["function"]["arguments"])}}
                                     for tc in m["tool_calls"]]} if m.get("tool_calls") else m for m in messages]
        inputs = tokenizer.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, return_dict=True,
                                               return_tensors="pt").to(model.device)
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return parse_mistral_output(tokenizer.decode(out[0, inputs["input_ids"].shape[1]:]), tokenizer.eos_token)
    return llm


def create_app():
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field

    class AuditRequest(BaseModel):
        question: str = Field(min_length=1, max_length=4000)
        content: str | None = Field(default=None, max_length=200_000, description="Code, config, headers or HTML.")
        language: str | None = Field(default=None, max_length=20)

    llm = http_llm(os.environ.get("LLM_BASE_URL", "http://localhost:8000/v1"), os.environ.get("LLM_MODEL", "grounded"))
    app = FastAPI(title="grounded-compliance audit API")

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok"}

    @app.post("/audit")
    async def audit(req: AuditRequest):
        start = time.perf_counter()
        try:
            r = await run_audit(llm, req.question, req.content, req.language)
        except httpx.HTTPError as e:
            raise HTTPException(502, f"LLM endpoint error: {type(e).__name__}") from e
        # Metadata only: questions, content and answers never reach the log.
        log.info(json.dumps({"tools": [c["name"] for c in r["tool_calls"]], "guard_passed": r["guard"]["passed"],
                             "ms": round((time.perf_counter() - start) * 1000)}))
        return {"answer": r["answer"], "guard": r["guard"], "finished": r["finished"],
                "tool_calls": [{k: c[k] for k in ("name", "arguments", "status")} for c in r["tool_calls"]]}
    return app


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="grounded-compliance", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    ask = sub.add_parser("ask", help="Ask one question, optionally about a file, and print the JSON result.")
    ask.add_argument("question")
    ask.add_argument("--file", help="Code, config, headers or HTML to audit.")
    ask.add_argument("--language", help="Language of --file, e.g. python.")
    serve = sub.add_parser("serve", help="Run the audit API (POST /audit).")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8080)
    for s in (ask, serve):
        s.add_argument("--llm", default=os.environ.get("LLM_BASE_URL", "http://localhost:8000/v1"),
                       help="OpenAI-compatible base URL (vLLM, llama-server, Ollama's /v1).")
        s.add_argument("--model", default=os.environ.get("LLM_MODEL", "grounded"))
    a = p.parse_args(argv)
    if a.command == "serve":
        import uvicorn
        os.environ.update(LLM_BASE_URL=a.llm, LLM_MODEL=a.model)
        logging.basicConfig(level=logging.INFO)
        uvicorn.run(create_app(), host=a.host, port=a.port)
        return 0
    content = open(a.file, encoding="utf-8").read() if a.file else None
    r = asyncio.run(run_audit(http_llm(a.llm, a.model), a.question, content, a.language))
    print(json.dumps({k: r[k] for k in ("answer", "guard", "finished")}, indent=2, ensure_ascii=False))
    return 0 if r["guard"]["passed"] and r["finished"] else 3


if __name__ == "__main__":
    sys.exit(main())
