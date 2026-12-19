"""Start the local API, record real HTTP requests, and benchmark inference."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd

from src.benchmark import benchmark

PORT = 8765
BASE = f"http://127.0.0.1:{PORT}"
PYTHON = str(Path(".venv/Scripts/python.exe")) if os.name == "nt" and Path(".venv/Scripts/python.exe").exists() else sys.executable
COMMAND = [PYTHON, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", str(PORT)]


def request(path, body=None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    try:
        with urlopen(req, timeout=90) as response:
            status, payload = response.status, response.read()
    except HTTPError as error:
        status, payload = error.code, error.read()
    return status, json.loads(payload), (time.perf_counter() - start) * 1000


def run_checks():
    orders = pd.read_csv("data/processed/orders_clean.csv").drop(columns="refund_requested")
    examples = json.loads(orders.head(2).to_json(orient="records"))
    invalid = {**examples[0], "items_count": 0}
    requests = [
        ("/predict-risk", examples[0], 200), ("/predict-risk", examples[1], 200), ("/predict-risk", invalid, 422),
        ("/triage", {"text": "My food has not arrived and it is late"}, 200),
        ("/triage", {"text": "My refund has not reached my bank"}, 200), ("/triage", {"text": "  "}, 422),
        ("/ask", {"message": "Hi, I am Aarav from Pune.", "session_id": "demo"}, 200),
        ("/ask", {"message": "What is my name?", "session_id": "demo"}, 200),
        ("/ask", {"message": "", "session_id": "demo"}, 422),
    ]
    env = os.environ.copy()
    env["PATH"] = str(Path(os.sys.executable).parent) + os.pathsep + env["PATH"]
    env["OMP_NUM_THREADS"] = "2"
    env["OPENBLAS_NUM_THREADS"] = "2"
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    server = subprocess.Popen(COMMAND, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, creationflags=flags)
    records = []
    try:
        for _ in range(120):
            if server.poll() is not None:
                raise RuntimeError("Local API exited before becoming ready: " + server.stderr.read().decode("utf-8", errors="replace"))
            try:
                health = request("/health")
                if health[0] == 200:
                    break
            except (URLError, TimeoutError):
                pass
            time.sleep(1)
        else:
            raise RuntimeError("Local API did not start")
        for path, body, expected in requests:
            status, response, ms = request(path, body)
            assert status == expected, (path, status, response)
            records.append({"path": path, "request": body, "status": status, "response": response, "ms": ms})
    finally:
        server.terminate()
        server.wait(timeout=20)
    timing = benchmark()
    report = ["# Local API and prediction log", "Start command", "```text\n" + " ".join(COMMAND) + "\n```",
              f"GET /health returned {health[0]} in {health[2]:.2f} ms."]
    for i, record in enumerate(records, 1):
        report.extend([f"## Request {i} · POST {record['path']}", f"HTTP {record['status']} in {record['ms']:.2f} ms.",
                       "Request\n\n```json\n" + json.dumps(record["request"], indent=2) + "\n```",
                       "Response\n\n```json\n" + json.dumps(record["response"], indent=2) + "\n```"])
    report.extend(["## Batch and real-time timing",
                   f"100 predict_one calls averaged {timing['single_average_ms']:.3f} ms per order.",
                   f"One predict_batch call over {timing['batch_orders']} orders took {timing['batch_total_ms']:.3f} ms, or {timing['batch_per_order_ms']:.3f} ms per order.",
                   f"The largest in-memory difference across 20 orders was {timing['max_in_memory_difference']:.3e}, within 1e-9. CSV round-trip probabilities also matched.",
                   "Use batch scoring for a nightly review queue because it amortizes feature preparation and model overhead.",
                   "Use single-order scoring for a live request because the caller needs an immediate result."])
    Path("docs/api_log.md").write_text("\n\n".join(report) + "\n", encoding="utf-8")
    return timing


if __name__ == "__main__":
    print(run_checks())
