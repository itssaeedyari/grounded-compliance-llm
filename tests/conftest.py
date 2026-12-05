# SPDX-License-Identifier: Apache-2.0
import asyncio
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MOCK_PCI = ROOT / "tests" / "fixtures" / "mock_pci_sample.json"
# A licensed PCI DSS dataset given by the person running the tests enables the no-PCI-text check; the tests
# themselves run against the synthetic mock, so they need no license.
_given = os.environ.get("PCI_DSS_DATA_PATH")
LICENSED_PCI = _given if _given and Path(_given).resolve() != MOCK_PCI else None
os.environ["PCI_DSS_DATA_PATH"] = str(MOCK_PCI)
os.environ["ASVS_MCP_RATE_LIMIT"] = "0"


@pytest.fixture(scope="session")
def small_dataset(tmp_path_factory) -> Path:
    from grounded_compliance.dataset_builder import build
    out = tmp_path_factory.mktemp("dataset")
    asyncio.run(build(seed=7, samples=60, out=out))
    return out


@pytest.fixture(scope="session")
def dataset_dir(small_dataset) -> Path:
    """The committed dataset when there is one, otherwise a small fresh build."""
    processed = ROOT / "data" / "processed"
    return processed if (processed / "train.jsonl").exists() else small_dataset
