# SPDX-License-Identifier: Apache-2.0
# The audit API: the tool loop, CitationGuard and the three MCP servers, in one small process.
#   docker build -f deploy/Dockerfile -t grounded-compliance-audit-api:0.1.0 .
# The image holds no PCI DSS text: mount your own PCI DSS dataset folder at /data/pci-dss (deploy/docker-compose.yml).
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --locked --no-editable --extra serve && rm /usr/local/bin/uv

RUN useradd --system --uid 10001 --no-create-home app
USER 10001
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 \
    PCI_DSS_DATA_PATH=/data/pci-dss/pci_dss_v4_0_1.json
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s CMD python -c \
    "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=4)"
CMD ["grounded-compliance", "serve", "--host", "0.0.0.0", "--port", "8080"]
