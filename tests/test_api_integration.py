from __future__ import annotations

import io
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import httpx
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVER_BUNDLE = REPO_ROOT / "dist" / "server.cjs"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _make_image_bytes(fmt: str = "JPEG", size: tuple[int, int] = (96, 96)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=(205, 42, 42)).save(buf, format=fmt)
    return buf.getvalue()


def _wait_ready(client: httpx.Client, url: str, timeout: float = 15.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            client.get(url, timeout=1.0)
            return True
        except Exception:
            time.sleep(0.2)
    return False


def _stop_process(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


def _start_express(port: int, extra_env: dict[str, str], client: httpx.Client) -> subprocess.Popen:
    env = os.environ.copy()
    env.update(
        {
            "NODE_ENV": "production",
            "PORT": str(port),
            "GEMINI_API_KEY": "",
            "ANALYSIS_PROVIDER": "gemini",
            "ML_API_URL": "http://127.0.0.1:18999",
        }
    )
    env.update(extra_env)
    proc = subprocess.Popen(
        ["node", str(SERVER_BUNDLE)],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if not _wait_ready(client, f"http://127.0.0.1:{port}/api/health"):
        out = proc.stdout.read() if proc.stdout else ""
        _stop_process(proc)
        raise RuntimeError(f"Express failed to boot on port {port}:\n{out}")
    return proc


def _start_uvicorn(port: int, client: httpx.Client) -> subprocess.Popen:
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "ml_backend.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if not _wait_ready(client, f"http://127.0.0.1:{port}/health"):
        out = proc.stdout.read() if proc.stdout else ""
        _stop_process(proc)
        raise RuntimeError(f"Uvicorn failed to boot on port {port}:\n{out}")
    return proc


requires_built_express = pytest.mark.skipif(
    not SERVER_BUNDLE.exists() or shutil.which("node") is None,
    reason="Run `npm run build` first (requires node and dist/server.cjs).",
)


@requires_built_express
def test_express_gemini_validation_and_missing_key() -> None:
    port = _free_port()
    jpg = _make_image_bytes("JPEG")

    with httpx.Client(trust_env=False, timeout=10.0) as client:
        proc = _start_express(
            port,
            {"ANALYSIS_PROVIDER": "gemini", "GEMINI_API_KEY": "YOUR_GEMINI_API_KEY"},
            client,
        )
        try:
            base = f"http://127.0.0.1:{port}"

            home = client.get(f"{base}/")
            assert home.status_code == 200
            assert "AgriGrade AI" in home.text

            # Unknown frontend route falls back to SPA index.html so React Router renders 404 UI
            spa_fallback = client.get(f"{base}/non-existent-route-test")
            assert spa_fallback.status_code == 200
            assert "AgriGrade AI" in spa_fallback.text

            health = client.get(f"{base}/api/health")
            assert health.status_code == 503
            hbody = health.json()
            assert hbody["provider"] == "gemini"
            assert hbody["ai_ready"] is False
            assert hbody["code"] == "AI_NOT_CONFIGURED"

            unknown = client.get(f"{base}/api/nonexistent")
            assert unknown.status_code == 404
            assert unknown.json()["error"] == "NOT_FOUND"

            # Missing image
            r = client.post(f"{base}/api/analyze", data={"produce_type": "apple"})
            assert r.status_code == 400 and r.json()["error"] == "NO_IMAGE"

            # Unsupported produce
            r = client.post(
                f"{base}/api/analyze",
                files={"image": ("a.jpg", jpg, "image/jpeg")},
                data={"produce_type": "stone"},
            )
            assert r.status_code == 400 and r.json()["error"] == "INVALID_PRODUCE_TYPE"

            # Invalid MIME
            r = client.post(
                f"{base}/api/analyze",
                files={"image": ("notes.txt", b"hello", "text/plain")},
                data={"produce_type": "apple"},
            )
            assert r.status_code == 415 and r.json()["error"] == "UNSUPPORTED_FORMAT"

            # Spoofed magic bytes
            r = client.post(
                f"{base}/api/analyze",
                files={"image": ("fake.jpg", b"not a valid jpeg payload", "image/jpeg")},
                data={"produce_type": "apple"},
            )
            assert r.status_code == 400 and r.json()["error"] == "INVALID_IMAGE_FILE"

            # Valid image with missing/placeholder API key -> 503
            r = client.post(
                f"{base}/api/analyze",
                files={"image": ("apple.jpg", jpg, "image/jpeg")},
                data={"produce_type": "apple"},
            )
            assert r.status_code == 503 and r.json()["error"] == "AI_NOT_CONFIGURED"
        finally:
            _stop_process(proc)


@requires_built_express
def test_express_and_live_fastapi_ml_integration() -> None:
    express_port = _free_port()
    ml_port = _free_port()
    jpg = _make_image_bytes("JPEG")

    with httpx.Client(trust_env=False, timeout=15.0) as client:
        express_proc = _start_express(
            express_port,
            {"ANALYSIS_PROVIDER": "ml", "ML_API_URL": f"http://127.0.0.1:{ml_port}"},
            client,
        )
        uv_proc: subprocess.Popen | None = None
        try:
            base = f"http://127.0.0.1:{express_port}"

            # 1. ML service stopped -> 503 ML_SERVICE_UNAVAILABLE
            h_down = client.get(f"{base}/api/health")
            assert h_down.status_code == 503
            assert h_down.json()["code"] == "ML_SERVICE_UNAVAILABLE"

            a_down = client.post(
                f"{base}/api/analyze",
                files={"image": ("apple.jpg", jpg, "image/jpeg")},
                data={"produce_type": "apple"},
            )
            assert a_down.status_code == 503
            assert a_down.json()["error"] == "ML_SERVICE_UNAVAILABLE"

            # 2. Start live FastAPI service (weights absent)
            uv_proc = _start_uvicorn(ml_port, client)

            h_up = client.get(f"{base}/api/health")
            assert h_up.status_code == 503
            h_up_body = h_up.json()
            assert h_up_body["code"] == "ML_MODELS_MISSING"
            assert h_up_body["supported_produce"] == ["apple"]

            # Apple request -> 503 ML_MODELS_MISSING (no fabricated result)
            a_apple = client.post(
                f"{base}/api/analyze",
                files={"image": ("apple.jpg", jpg, "image/jpeg")},
                data={"produce_type": "apple"},
            )
            assert a_apple.status_code == 503
            assert a_apple.json()["error"] == "ML_MODELS_MISSING"

            # Unsupported produce -> 422 UNSUPPORTED_PRODUCE
            a_banana = client.post(
                f"{base}/api/analyze",
                files={"image": ("banana.jpg", jpg, "image/jpeg")},
                data={"produce_type": "banana"},
            )
            assert a_banana.status_code == 422
            assert a_banana.json()["error"] == "UNSUPPORTED_PRODUCE"
        finally:
            _stop_process(uv_proc)
            _stop_process(express_proc)


@requires_built_express
def test_express_upstream_contract_and_error_sanitization() -> None:
    mock_port = _free_port()
    express_port = _free_port()
    jpg = _make_image_bytes("JPEG")
    behavior = {"mode": "valid"}

    class MockMlHandler(BaseHTTPRequestHandler):
        def log_message(self, _fmt, *_args):
            pass

        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    json.dumps({"status": "ok", "ai_ready": True, "supported_produce": ["apple"]}).encode()
                )

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            mode = behavior["mode"]
            if mode == "valid":
                payload = {
                    "success": True,
                    "ai_available": True,
                    "produce": "apple",
                    "quality_score": 87,
                    "grade": "B",
                    "ripeness": {"stage": "Ripe", "confidence": 0.91},
                    "defects": [
                        {
                            "type": "bruise",
                            "confidence": 0.84,
                            "severity": "medium",
                            "affected_area_percent": 4.2,
                            "bbox": [100, 120, 350, 380],
                        }
                    ],
                    "total_defect_area_percent": 4.2,
                    "recommendation": "Normal retail",
                    "model_confidence": 0.875,
                    "explanation": "Moderate bruise detected.",
                    "model_version": {"freshness": "apple-freshness-v1", "defects": "apple-defects-v1"},
                }
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(payload).encode())
            elif mode == "invalid_json":
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(b"not json")
            elif mode == "internal_500":
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"detail": "INTERNAL_SECRET_STACK_TRACE"}).encode())

    server = HTTPServer(("127.0.0.1", mock_port), MockMlHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    with httpx.Client(trust_env=False, timeout=10.0) as client:
        express_proc = _start_express(
            express_port,
            {"ANALYSIS_PROVIDER": "ml", "ML_API_URL": f"http://127.0.0.1:{mock_port}"},
            client,
        )
        try:
            base = f"http://127.0.0.1:{express_port}"

            assert client.get(f"{base}/api/health").status_code == 200

            behavior["mode"] = "valid"
            r_ok = client.post(
                f"{base}/api/analyze",
                files={"image": ("apple.jpg", jpg, "image/jpeg")},
                data={"produce_type": "apple"},
            )
            assert r_ok.status_code == 200
            body = r_ok.json()
            assert body["provider"] == "ml"
            assert body["quality_score"] == 87
            assert body["grade"] == "B"

            behavior["mode"] = "invalid_json"
            r_bad = client.post(
                f"{base}/api/analyze",
                files={"image": ("apple.jpg", jpg, "image/jpeg")},
                data={"produce_type": "apple"},
            )
            assert r_bad.status_code == 502 and r_bad.json()["error"] == "INVALID_AI_RESPONSE"

            behavior["mode"] = "internal_500"
            r_err = client.post(
                f"{base}/api/analyze",
                files={"image": ("apple.jpg", jpg, "image/jpeg")},
                data={"produce_type": "apple"},
            )
            assert r_err.status_code == 502
            assert "INTERNAL_SECRET_STACK_TRACE" not in r_err.text
        finally:
            _stop_process(express_proc)
            server.shutdown()
