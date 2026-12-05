# SPDX-License-Identifier: Apache-2.0
"""The package's chat template: the system prompt reaches every round, and each conversation renders as a prefix of
its continuation, which training needs to find the assistant turns."""
import json

import pytest

from grounded_compliance.mcp_tools import CHAT_TEMPLATE, SYSTEM_PROMPT, openai_tools

jinja2 = pytest.importorskip("jinja2")


def render(messages: list[dict]) -> str:
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(msg):
        raise ValueError(msg)
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda x: json.dumps(x, ensure_ascii=False)  # as transformers renders it
    return env.from_string(CHAT_TEMPLATE).render(messages=messages, tools=openai_tools(), bos_token="<s>",
                                                 eos_token="</s>", raise_exception=raise_exception)


def test_system_prompt_in_every_round_and_prefix_stable(small_dataset):
    for line in (small_dataset / "train.jsonl").read_text(encoding="utf-8").splitlines()[:20]:
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}] + json.loads(line)["messages"]
        prev = ""
        for i in range(1, len(msgs)):
            text = render(msgs[:i + 1])
            assert text.startswith(prev), f"prefix {i} changes earlier text"
            assert text.count(SYSTEM_PROMPT) == 1 and text.count("[AVAILABLE_TOOLS]") == 1
            prev = text
