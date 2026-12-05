# SPDX-License-Identifier: Apache-2.0
"""The model-facing tool list and in-process calls to the three MCP servers.

The dataset builder, the evaluator and the audit API all call tools through call_tool, so the model sees the same
tool results in training as at runtime. PCI DSS lookup results are reduced to requirement IDs there. The model sees
12 of the servers' 27 tools, with short descriptions (assets/tools.json): the full definitions take about 8,600
tokens, more than a laptop can prefill quickly."""

import importlib
import json
from functools import cache
from importlib.resources import files

from mcp.server.mcpserver.exceptions import ToolError

from .citation_guard import CANONICAL

SERVERS = {"asvs": "asvs_mcp.server", "pci": "pci_dss_mcp.server", "privacy": "privacy_mcp.server"}
ASSETS = files("grounded_compliance") / "assets"
SYSTEM_PROMPT = (ASSETS / "system_prompt.txt").read_text(encoding="utf-8").strip()
TOOLS = {t["name"]: t for t in json.loads((ASSETS / "tools.json").read_text(encoding="utf-8"))}
# Mistral-7B-Instruct-v0.3's template with one change: the system prompt goes with the last user message in every
# round, as mistral_common renders it. The original drops it once a tool call follows, so the answer round would
# run without the rules. Training, the merged model, the GGUF files and the evaluation all use this template.
CHAT_TEMPLATE = (ASSETS / "chat_template.jinja").read_text(encoding="utf-8")
TYPES = {"string": str, "integer": int, "boolean": bool}


def openai_tools() -> list[dict]:
    return [{"type": "function", "function": {k: t[k] for k in ("name", "description", "parameters")}}
            for t in TOOLS.values()]


@cache
def server(name: str):
    return importlib.import_module(SERVERS[name]).mcp


def check_args(tool: dict, args) -> str | None:
    """The problem with a model's arguments, or None when they fit the model-facing schema."""
    if not isinstance(args, dict):
        return "arguments must be a JSON object"
    props, required = tool["parameters"]["properties"], tool["parameters"]["required"]
    if extra := sorted(set(args) - set(props)):
        return f"unknown argument(s): {', '.join(extra)}"
    if missing := [k for k in required if k not in args]:
        return f"missing argument(s): {', '.join(missing)}"
    for key, value in args.items():
        spec = props[key]
        if not isinstance(value, TYPES[spec["type"]]) or (spec["type"] == "integer" and isinstance(value, bool)):
            return f"{key} must be a {spec['type']}"
        if "enum" in spec and value not in spec["enum"]:
            return f"{key} must be one of: {', '.join(map(str, spec['enum']))}"
    return None


def compact(text: str) -> str:
    """Re-serialize JSON results without whitespace: same content, fewer tokens. Markdown results pass through."""
    try:
        return json.dumps(json.loads(text), ensure_ascii=False, separators=(",", ":"))
    except ValueError:
        return text


def strip_pci_text(text: str) -> str:
    """Drop every string of more than three words that is not a canonical ID: requirement titles and text from the
    licensed PCI DSS dataset. IDs, scores, counts and short enums stay."""
    def keep(v) -> bool:
        return not (isinstance(v, str) and len(v.split()) > 3 and not CANONICAL.match(v))

    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items() if keep(v)}
        if isinstance(x, list):
            return [clean(v) for v in x if keep(v)]
        return x
    return json.dumps(clean(json.loads(text)), ensure_ascii=False, separators=(",", ":"))


async def call_tool(name: str, args, content: str | None = None) -> tuple[str, str]:
    """Run one model tool call. Returns (result text, status): status is "ok", "error" (the tool ran and failed,
    e.g. an unknown requirement ID or no PCI DSS dataset) or "invalid" (the model's call was malformed).
    content is the code or config the user submitted; it replaces the tool's input parameter."""
    tool = TOOLS.get(name)
    if tool is None:
        return f"Error: unknown tool '{name}'.", "invalid"
    if problem := check_args(tool, args):
        return f"Error: {problem}.", "invalid"
    args = dict(args)
    if inject := tool.get("inject"):
        if not content:
            return "Error: no code or config was submitted to scan.", "error"
        args[inject] = content
    try:
        result = await server(tool["server"]).call_tool(name, args)
    except ToolError as e:
        return str(e), "error"
    text = "".join(getattr(c, "text", "") for c in result.content)
    if result.is_error:
        return text, "error"
    text = compact(text)
    # PCI DSS lookups give the model IDs only, in training and at runtime alike: the licensed wording cannot reach
    # an answer, an evaluation report or a log.
    return (strip_pci_text(text) if tool["server"] == "pci" and not inject else text), "ok"
