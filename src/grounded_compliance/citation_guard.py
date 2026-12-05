# SPDX-License-Identifier: Apache-2.0
"""CitationGuard: every requirement ID in an answer must appear in that answer's tool results.

IDs are matched in any case and with any standard version, so a lowercase or wrong-version ID (asvs-5.0.0:v6.2.1,
PCI-DSS-4.0:8.3.6) counts as ungrounded instead of slipping past. Bare IDs without the prefix (V6.2.1, "requirement
8.4.2") are not checked: the model is trained to always write the canonical form."""

import re

from asvs_mcp.security import mask_pans, redact_known_secrets

ID = re.compile(r"(?i)\b(?:ASVS-\d+(?:\.\d+)*:V\d+(?:\.\d+)*|PCI-DSS-\d+(?:\.\d+)*:(?:A\d+|\d+)(?:\.\d+)*"
                r"|PRIVACY:[A-Z]{2}(?:-[A-Z0-9]+)?(?::[A-Z0-9_]+)?)\b")
CANONICAL = re.compile(r"^(?:ASVS-5\.0\.0:V\d+(?:\.\d+)*|PCI-DSS-4\.0\.1:(?:A\d+|\d+)(?:\.\d+)*"
                       r"|PRIVACY:[A-Z]{2}(?:-[A-Z0-9]+)?(?::[A-Z0-9_]+)?)$")
REMOVED = "[unverified ID removed]"


def extract_ids(text: str) -> list[str]:
    """IDs in order of first appearance, exactly as written."""
    return list(dict.fromkeys(ID.findall(text or "")))


def check(answer: str, tool_results: list[str]) -> dict:
    allowed = {i for text in tool_results for i in extract_ids(text)}
    cited = extract_ids(answer)
    ungrounded = [i for i in cited if i not in allowed]
    return {"passed": not ungrounded, "cited": cited, "ungrounded": ungrounded}


def redact(answer: str, ungrounded: list[str]) -> str:
    bad = set(ungrounded)
    return ID.sub(lambda m: REMOVED if m.group(0) in bad else m.group(0), answer)


def mask(text: str) -> str:
    """Card numbers to first six and last four digits, known secret formats to their first four characters."""
    return redact_known_secrets(mask_pans(text))
