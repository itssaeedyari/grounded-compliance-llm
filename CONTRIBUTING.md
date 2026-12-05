# Contributing

Thanks for helping improve this project. Please read the content rules first: they are the things a pull request must never get wrong.

## Content rules

- **No PCI SSC text.** PCI DSS documents are copyrighted by PCI Security Standards Council, LLC. Code, tests, training data, docs and the demo GIF hold PCI DSS requirement IDs only. Your licensed dataset, built with `pci-dss-mcp-build`, never enters the repository, an issue or a pull request: git ignores `data/processed/` and `deploy/pci-dss/` for this reason. With `PCI_DSS_DATA_PATH` set, `tests/test_dataset_schema.py` fails when an 8-word run of the standard's text appears in the training data.
- **The MCP server versions stay pinned.** The model was trained on the exact outputs of the server versions pinned in `pyproject.toml`. A new server version needs a new dataset, an evaluation run and usually a retrain, released as a new version of this project. Never bump one on its own.
- **One tool loop.** The dataset builder, the evaluator and the runtime call tools through `mcp_tools.call_tool`, with the system prompt, tool list and chat template in `src/grounded_compliance/assets/`. A change there changes what the model was trained on: rebuild the dataset and run the pipeline's dry run.
- **No real secrets or personal data.** Never put real credentials, keys, tokens, card numbers or personal data in code, tests, issues or pull requests. Use obviously fake values.

## How to contribute

This project follows gitflow. `main` holds released versions and `develop` is where new work comes together. Every change goes in through a pull request, and CI (`test (3.11)` and `test (3.13)`) must pass before it can be merged.

1. **Open an issue.** Search the existing issues first, then use the [bug report or feature request form](https://github.com/itssaeedyari/grounded-compliance-llm/issues/new/choose). Typo fixes and other one-line changes can skip to step 3.
2. **Agree on the approach in the issue.** Comment with how you plan to solve it and wait for a maintainer to confirm and assign the issue to you. This saves you from writing code that cannot be accepted, such as a change that would need a retrain.
3. **Fork the repository and branch from `develop`.**

   ```bash
   git clone https://github.com/<your-username>/grounded-compliance-llm.git
   cd grounded-compliance-llm
   git remote add upstream https://github.com/itssaeedyari/grounded-compliance-llm.git
   git fetch upstream
   git switch -c feature/42-short-name upstream/develop
   ```

   Name the branch `feature/<issue>-<short-name>` for features and documentation, or `fix/<issue>-<short-name>` for bug fixes. Maintainers can branch in this repository instead of a fork.
4. **Make the change and run the [checks](#checks).** Keep it to one change, with tests, and add a line under Unreleased in [`CHANGELOG.md`](CHANGELOG.md) if users will notice it. Do not commit generated files, model files, local configs or secrets.
5. **Open a pull request into `develop`**, never into `main`. Fill in the template and write `Closes #42` in the description so the pull request is linked to its issue and the issue closes when it is merged.
6. **Respond to the review.** A maintainer reviews every pull request. Answer comments by pushing new commits to the same branch, and do not force-push once the review has started, so the reviewer can see what changed. If your branch conflicts with `develop`, run `git fetch upstream && git merge upstream/develop` and push.
7. **A maintainer merges it.** Once CI passes and the review is approved, a maintainer squash-merges the pull request into `develop`. Your change ships to `main` with the next release.

By contributing, you agree that your contributions are licensed under the [Apache License 2.0](LICENSE).

## Releases and hotfixes (maintainers)

A release that changes the dataset, training, the chat template or a pinned MCP server needs a full training run first ([cloud runbook](docs/cloud_training_runbook.md)). Every model file must pass the gates, and the models go to Hugging Face before the tag.

**Release checklist**

Before the release:

- [ ] Everything for the release is merged into `develop`, and CI is green.
- [ ] The GitHub repository is public. The Hugging Face model card is this README, and its badges and tour GIF load from GitHub.
- [ ] If the tour output changed, `docs/demo.gif` is re-rendered (see [Updating the demo GIF](#updating-the-demo-gif)).
- [ ] A pull request into `develop` bumps the version in `pyproject.toml` and the image tag in `deploy/docker-compose.yml` and `deploy/Dockerfile`, with `uv lock` run afterwards. In the same pull request, [`CHANGELOG.md`](CHANGELOG.md) moves the Unreleased entries under a heading for the new version and date, and gets a link for it.

The release:

- [ ] Open a pull request from `develop` into `main` and merge it with **Create a merge commit**, never squash: a squash gives `main` a commit that `develop` does not have, and the next release pull request conflicts.
- [ ] Publish the release: `gh release create vX.Y.Z --target main --generate-notes`.

After the release:

- [ ] Open a pull request from `main` into `develop` and merge it with **Create a merge commit**, so `develop` is not behind `main`.
- [ ] Deployed servers: `git pull` on `main`, then rebuild the audit API ([deployment](docs/deployment.md)).

**Hotfix:** for an urgent fix to a released version, branch `hotfix/<issue>-<short-name>` from `main` and open a pull request into `main`. Merge it with a merge commit and publish a patch release as above. Then open a second pull request from the same branch into `develop` so the next release does not lose the fix.

## Setup

```bash
uv sync --extra dev --extra serve
```

The `train` and `quant` extras (torch, llmcompressor) are for the GPU server: `scripts/cloud_bootstrap.sh` installs them there.

## Checks

Run these before opening a pull request. CI runs the same ones on Python 3.11 and 3.13.

```bash
uv run ruff check .
uv run pytest
```

If you changed the dataset builder, training, evaluation, quantization or publishing code, also run the pipeline's dry run, as in step 1 of the [cloud runbook](docs/cloud_training_runbook.md). It needs the `train` extra: `uv sync --extra dev --extra serve --extra train`. The dry run cannot see the GPU stack: a change to model server flags, quantization or the server setup is checked by `./scripts/run_training_pipeline.sh --smoke` on a GPU server before the next release.

## Updating the demo GIF

If your change alters anything the README tour shows (tool calls, the answer format, CitationGuard, setup commands), re-render it against a model server and commit the new `docs/demo.gif`:

```bash
llama-server -hf itssaeedyari/grounded-compliance-mistral-7b-GGUF:Q4_K_M --jinja -c 8192 --temp 0 --port 8000 &
PCI_DSS_DATA_PATH=~/pci-dss/pci_dss_v4_0_1.json uv run --extra dev python scripts/make_demo_gif.py
```

It needs the DejaVu Sans Mono font. Every tool call, answer and guard result in the tour comes from that run, and the script stops if the answer cited an ID no tool returned or, with `PCI_DSS_DATA_PATH` set, repeats the standard's text. `--mock --out /tmp/layout.gif` checks the layout without a model and never writes `docs/demo.gif`.
