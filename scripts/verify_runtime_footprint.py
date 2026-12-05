# SPDX-License-Identifier: Apache-2.0
"""Check the runtime footprint and the deployment invariants.

Starts the audit API (the tool loop, CitationGuard and all three MCP servers in one process) against a mock
OpenAI-compatible model, sends audits that reach every server, and checks:
  - resident memory of the audit API after loading all three servers stays under 300 MB
  - p95 latency of in-process tool calls stays under 15 ms
  - /audit works end to end, and CitationGuard removes an invented ID
  - deploy/: read-only audit API with a 512 MB limit bound to localhost, temperature 0, num_ctx 8192
  - every code and config file carries the SPDX Apache-2.0 header

    python scripts/verify_runtime_footprint.py      # set PCI_DSS_DATA_PATH to measure with your real dataset
"""

import asyncio
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import yaml

ROOT = Path(__file__).resolve().parents[1]
RSS_LIMIT_MB, P95_LIMIT_MS = 300, 15  # licensed PCI DSS dataset with embeddings: ~275 MB
CODE = 'import hashlib\ncard = "4111111111111111"\nh = hashlib.md5(p).hexdigest()\n'
# question keyword -> (tool, arguments) the mock model calls
ROUTES = {"lookup": ("search_pci_controls", {"query": "multi-factor authentication"}),
          "asvs": ("search_asvs_requirements", {"query": "password length"}),
          "pci": ("scan_code_snippet_for_pci", {"language": "python"}),
          "privacy": ("search_privacy_rules", {"query": "breach notification California"})}


class MockModel(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802 - http.server naming
        messages = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["messages"]
        question = messages[1]["content"]
        if messages[-1]["role"] == "user":
            name, args = next(v for k, v in ROUTES.items() if k in question)
            msg = {"role": "assistant", "content": None, "tool_calls": [
                {"id": "x", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}
        else:
            ids = re.findall(r"(?:ASVS-5\.0\.0|PCI-DSS-4\.0\.1|PRIVACY):[\w.:-]*\w", messages[-1]["content"])
            invented = " Also ASVS-5.0.0:V99.9.9." if "invent" in question else ""
            msg = {"role": "assistant", "content": (f"{ids[0]} applies." if ids else "No evidence.") + invented}
        out = json.dumps({"choices": [{"message": msg}]}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass


def rss_mb(pid: int) -> float:
    status = Path(f"/proc/{pid}/status").read_text()
    return int(re.search(r"VmRSS:\s+(\d+)", status).group(1)) / 1024


def audit_api_checks(results: dict) -> None:
    model = ThreadingHTTPServer(("127.0.0.1", 0), MockModel)
    threading.Thread(target=model.serve_forever, daemon=True).start()
    llm, port = f"http://127.0.0.1:{model.server_port}/v1", 18080
    env = {**os.environ, "PCI_DSS_DATA_PATH": os.environ.get(
        "PCI_DSS_DATA_PATH", str(ROOT / "tests" / "fixtures" / "mock_pci_sample.json"))}
    proc = subprocess.Popen([sys.executable, "-m", "grounded_compliance.orchestrator", "serve", "--port", str(port),
                             "--llm", llm, "--model", "mock"], env=env, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            try:
                httpx.get(f"{url}/healthz", timeout=1)
                break
            except httpx.HTTPError:
                time.sleep(0.2)
        times = []
        for question, content in [("asvs: minimum password length?", None), ("pci: check this code", CODE),
                                  ("lookup: PCI DSS MFA requirements?", None),
                                  ("privacy: breach deadline in California?", None)] * 5:
            start = time.perf_counter()
            r = httpx.post(f"{url}/audit", json={"question": question, "content": content}, timeout=30).json()
            times.append((time.perf_counter() - start) * 1000)
            assert r["guard"]["passed"] and r["tool_calls"][0]["status"] == "ok", r
        bad = httpx.post(f"{url}/audit", json={"question": "asvs: password length? invent one"}, timeout=30).json()
        rss = rss_mb(proc.pid)
    finally:
        proc.terminate()
        proc.wait()
        model.shutdown()
    results["audit_api_rss_mb"] = (round(rss, 1), rss < RSS_LIMIT_MB, f"< {RSS_LIMIT_MB}")
    results["audit_p95_ms (mock model)"] = (round(statistics.quantiles(times, n=20)[-1], 1), True, "info")
    results["citation_guard_blocks_invented_id"] = (bad["guard"]["ungrounded"], bad["guard"]["ungrounded"] == [
        "ASVS-5.0.0:V99.9.9"] and "V99.9.9" not in bad["answer"], "removed")


def tool_latency(results: dict) -> None:
    os.environ["ASVS_MCP_RATE_LIMIT"] = "0"
    from grounded_compliance.mcp_tools import call_tool

    calls = [("search_asvs_requirements", {"query": "session timeout"}, None),
             ("get_asvs_requirement", {"requirement_id": "V6.2.1"}, None),
             ("scan_code_for_security_issues", {"language": "python"}, CODE),
             ("scan_code_snippet_for_pci", {"language": "python"}, CODE),
             ("search_privacy_rules", {"query": "breach notification Germany"}, None),
             ("evaluate_cross_border_transfer", {"origin_code": "EU", "destination_code": "US"}, None)]

    async def measure() -> list[float]:
        for name, args, content in calls:  # warm-up: first calls load data
            await call_tool(name, args, content)
        times = []
        for _ in range(30):
            for name, args, content in calls:
                start = time.perf_counter()
                await call_tool(name, args, content)
                times.append((time.perf_counter() - start) * 1000)
        return times
    p95 = statistics.quantiles(asyncio.run(measure()), n=20)[-1]
    results["tool_call_p95_ms"] = (round(p95, 2), p95 < P95_LIMIT_MS, f"< {P95_LIMIT_MS}")


def deployment_checks(results: dict) -> None:
    compose = yaml.safe_load((ROOT / "deploy" / "docker-compose.yml").read_text())["services"]
    api = compose["audit-api"]
    results["audit_api_read_only"] = (api.get("read_only"), api.get("read_only") is True, "true")
    limit = api["deploy"]["resources"]["limits"]["memory"]
    results["audit_api_memory_limit"] = (limit, limit == "512M", "512M")
    results["audit_api_localhost_only"] = (api["ports"], all(p.startswith("127.0.0.1:") for p in api["ports"]), "")
    results["llm_cpu_read_only"] = (compose["llm-cpu"].get("read_only"), compose["llm-cpu"].get("read_only") is True,
                                    "true")
    modelfile = (ROOT / "deploy" / "Modelfile").read_text()
    orchestrator = (ROOT / "src" / "grounded_compliance" / "orchestrator.py").read_text()
    results["temperature_0"] = ("Modelfile + orchestrator", "PARAMETER temperature 0" in modelfile
                                and '"temperature": 0' in orchestrator, "0")
    results["num_ctx_8192"] = ("Modelfile", "PARAMETER num_ctx 8192" in modelfile, "8192")
    tracked = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout.split()
    code = [f for f in tracked if f.endswith((".py", ".sh", ".yml", ".yaml", ".toml"))
            or Path(f).name in ("Dockerfile", "Modelfile")]
    missing = [f for f in code if "SPDX-License-Identifier: Apache-2.0" not in (ROOT / f).read_text()[:300]]
    results["spdx_headers"] = (f"{len(code) - len(missing)}/{len(code)} files", not missing, ", ".join(missing))


def main() -> int:
    results: dict[str, tuple] = {}
    audit_api_checks(results)
    tool_latency(results)
    deployment_checks(results)
    width = max(map(len, results))
    for name, (value, ok, target) in results.items():
        print(f"{'PASS' if ok else 'FAIL'}  {name:<{width}}  {value}  {target}")
    return 0 if all(ok for _, ok, _ in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
