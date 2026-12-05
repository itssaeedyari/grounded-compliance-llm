# SPDX-License-Identifier: Apache-2.0
"""The model-facing tool list must stay a faithful subset of the pinned servers' tools."""
import asyncio
import json

import pytest

from grounded_compliance.mcp_tools import SYSTEM_PROMPT, TOOLS, call_tool, check_args, openai_tools, server

JSON_TYPE = {"string": "string", "integer": "integer", "boolean": "boolean"}


def server_schema(tool: dict) -> dict:
    tools = asyncio.run(server(tool["server"]).list_tools())
    return next(t.input_schema for t in tools if t.name == tool["name"])


def types_of(spec: dict) -> set:
    return {s.get("type") for s in spec.get("anyOf", [spec])}


@pytest.mark.parametrize("name", sorted(TOOLS))
def test_tool_matches_its_server(name):
    tool, real = TOOLS[name], server_schema(TOOLS[name])
    for param, spec in tool["parameters"]["properties"].items():
        assert param in real["properties"], f"{name}.{param} is not a parameter of the server tool"
        assert JSON_TYPE[spec["type"]] in types_of(real["properties"][param]), f"{name}.{param} type"
    assert set(tool["parameters"]["required"]) | ({tool["inject"]} if "inject" in tool else set()) == set(
        real.get("required", [])), f"{name}: required parameters differ from the server"
    if "inject" in tool:
        assert tool["inject"] not in tool["parameters"]["properties"]


def test_model_tool_list_stays_small():
    # About 1,100 tokens (chars / 4); the servers' full definitions are about 8,600.
    assert len(json.dumps(openai_tools(), separators=(",", ":"))) + len(SYSTEM_PROMPT) < 7000


@pytest.mark.parametrize("args, problem", [
    ({"query": "x", "bogus": 1}, "unknown argument"), ({}, "missing argument"), ({"query": 3}, "must be a string"),
    ({"query": "x", "level": True}, "must be a integer"), ({"query": "x", "level": 4}, "must be one of"),
    ("not a dict", "JSON object")])
def test_check_args_rejects_malformed_calls(args, problem):
    assert problem in check_args(TOOLS["search_asvs_requirements"], args)


def test_call_tool_statuses():
    assert asyncio.run(call_tool("no_such_tool", {}))[1] == "invalid"
    text, status = asyncio.run(call_tool("get_asvs_requirement", {"requirement_id": "V99.1.1"}))
    assert status == "error" and "No ASVS" in text
    text, status = asyncio.run(call_tool("scan_code_for_security_issues", {"language": "python"}))
    assert status == "error" and "no code" in text
    text, status = asyncio.run(call_tool("search_asvs_requirements", {"query": "password length"}))
    assert status == "ok" and text == json.dumps(json.loads(text), ensure_ascii=False, separators=(",", ":"))


def test_pci_lookup_results_carry_ids_only():
    # The same reduction in the builder, the evaluator and the runtime: the dataset's wording never reaches the model.
    text, status = asyncio.run(call_tool("search_pci_controls", {"query": "card numbers display"}))
    assert status == "ok" and "PCI-DSS-4.0.1:3.4.1" in text and "MOCK" not in text and "title" not in text
