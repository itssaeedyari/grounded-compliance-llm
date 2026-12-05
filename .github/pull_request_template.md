## What does this change?

<!-- One or two sentences. -->

Closes #<!-- issue number -->

## Checklist

See [CONTRIBUTING.md](../CONTRIBUTING.md) for details.

- [ ] The approach was agreed in the linked issue, and this pull request targets `develop` (only maintainer releases and hotfixes target `main`)
- [ ] No PCI SSC text and no licensed PCI DSS dataset in code, tests, data or docs
- [ ] No real secrets, credentials, card numbers or personal data anywhere in this pull request
- [ ] The pinned MCP server versions are unchanged, or this pull request comes with a new dataset and evaluation run
- [ ] Tests cover the change, and `uv run ruff check .` and `uv run pytest` pass
- [ ] If dataset, training, evaluation, quantization or publishing code changed: `./scripts/run_training_pipeline.sh --dry-run` passes
- [ ] README, CHANGELOG (under Unreleased) or CONTRIBUTING updated if behavior or setup changed
