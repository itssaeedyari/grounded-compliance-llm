# Security Policy

## Reporting a vulnerability

Please report vulnerabilities privately, not in public issues, discussions or pull requests: use [Report a vulnerability](https://github.com/itssaeedyari/grounded-compliance-llm/security/advisories/new) on the repository's Security tab (GitHub private vulnerability reporting). Only the maintainer sees the report, and the fix and the advisory are coordinated with you there.

Include the version, the model file and model server, how to reproduce the issue and what an attacker could do with it. Do not include real secrets, credentials or text from the PCI DSS standard.

Examples of what counts: an answer that still holds a requirement ID no tool returned after CitationGuard; a card number or secret from submitted content that reaches the model server unmasked; questions, submitted content or answers written to the audit API log; submitted content that makes a tool write files, make network calls or run commands; or PCI SSC text in the training data or in a published model repository.

The audit API has no authentication of its own and is published on localhost only. Exposing it without a reverse proxy that adds authentication is a deployment issue, not a vulnerability in this project.

## Supported versions

Fixes are made in the latest release. Please check that the issue still exists there.
