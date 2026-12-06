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
            "GROQ_API_KEY": "",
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


def _start_uvicorn(
    port: int, client: httpx.Client, extra_env: dict[str, str] | None = None
) -> subprocess.Popen:
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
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
        env=env,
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
def test_express_and_live_fastapi_ml_integration(tmp_path: Path) -> None:
    express_port = _free_port()
    ml_port = _free_port()
    jpg = _make_image_bytes("JPEG")
    missing_weights_env = {
        "FRESHNESS_WEIGHTS_PATH": str(tmp_path / "missing_freshness.pt"),
        "DEFECT_WEIGHTS_PATH": str(tmp_path / "missing_defects.pt"),
    }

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

            # 2. Start live FastAPI service (isolated missing weights)
            uv_proc = _start_uvicorn(ml_port, client, extra_env=missing_weights_env)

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
                            "mask_polygon": [[100, 120], [350, 120], [350, 380], [100, 380]],
                        }
                    ],
                    "apple_mask_polygon": [[50, 50], [950, 50], [950, 950], [50, 950]],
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
            assert body["apple_mask_polygon"] == [[50, 50], [950, 50], [950, 950], [50, 950]]
            assert body["defects"][0]["mask_polygon"] == [[100, 120], [350, 120], [350, 380], [100, 380]]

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


@requires_built_express
def test_express_gemini_fallback_and_end_to_end_grading(tmp_path: Path) -> None:
    """Verify ML -> Gemini fallback when ML is unavailable or produce is unsupported,
    and end-to-end grading via the real @google/genai client pointed at a local HTTP test stub."""
    gemini_stub_port = _free_port()
    ml_port = _free_port()
    express_port = _free_port()
    jpg = _make_image_bytes("JPEG")

    stub_payload = {
        "success": True,
        "ai_available": True,
        "produce": "apple",
        "quality_score": 86,
        "grade": "B",
        "ripeness": {"stage": "Ripe", "confidence": 0.92},
        "defects": [
            {
                "type": "bruise",
                "confidence": 0.85,
                "severity": "low",
                "affected_area_percent": 2.4,
                "bbox": [120, 140, 260, 280],
            }
        ],
        "total_defect_area_percent": 2.4,
        "recommendation": "Normal retail",
        "model_confidence": 0.89,
        "explanation": "Minor surface bruise detected on visible area.",
    }

    class LocalGeminiStubHandler(BaseHTTPRequestHandler):
        def log_message(self, _fmt, *_args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [{"text": json.dumps(stub_payload)}],
                        },
                        "finishReason": "STOP",
                    }
                ]
            }
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

    gemini_stub = HTTPServer(("127.0.0.1", gemini_stub_port), LocalGeminiStubHandler)
    gemini_thread = threading.Thread(target=gemini_stub.serve_forever, daemon=True)
    gemini_thread.start()

    with httpx.Client(trust_env=False, timeout=15.0) as client:
        express_proc = _start_express(
            express_port,
            {
                "ANALYSIS_PROVIDER": "ml",
                "ML_API_URL": f"http://127.0.0.1:{ml_port}",
                "ML_FALLBACK_TO_GEMINI": "true",
                "GEMINI_API_KEY": "test-local-stub-key",
                "GEMINI_API_BASE_URL": f"http://127.0.0.1:{gemini_stub_port}",
            },
            client,
        )
        uv_proc: subprocess.Popen | None = None
        try:
            base = f"http://127.0.0.1:{express_port}"

            # 1. ML stopped, fallback enabled -> /api/health reports 200 with ML_FALLBACK_GEMINI_ACTIVE
            h = client.get(f"{base}/api/health")
            assert h.status_code == 200
            hbody = h.json()
            assert hbody["provider"] == "ml"
            assert hbody["ml_ready"] is False
            assert hbody["fallback_available"] is True
            assert hbody["ai_ready"] is True
            assert hbody["code"] == "ML_FALLBACK_GEMINI_ACTIVE"

            # 2. ML stopped -> POST /api/analyze falls back honestly to Gemini (provider="gemini", fallback_used=True)
            r_down = client.post(
                f"{base}/api/analyze",
                files={"image": ("apple.jpg", jpg, "image/jpeg")},
                data={"produce_type": "apple"},
            )
            assert r_down.status_code == 200
            b_down = r_down.json()
            assert b_down["provider"] == "gemini"
            assert b_down["fallback_used"] is True
            assert "unavailable" in b_down["fallback_reason"].lower()
            assert b_down["quality_score"] == 86
            assert b_down["grade"] == "B"

            # 3. Start live FastAPI (isolated missing weights) -> non-Apple produce ("mango") also falls back cleanly
            uv_proc = _start_uvicorn(
                ml_port,
                client,
                extra_env={
                    "FRESHNESS_WEIGHTS_PATH": str(tmp_path / "missing_freshness.pt"),
                    "DEFECT_WEIGHTS_PATH": str(tmp_path / "missing_defects.pt"),
                },
            )
            stub_payload["produce"] = "mango"
            r_mango = client.post(
                f"{base}/api/analyze",
                files={"image": ("mango.jpg", jpg, "image/jpeg")},
                data={"produce_type": "mango"},
            )
            assert r_mango.status_code == 200
            b_mango = r_mango.json()
            assert b_mango["provider"] == "gemini"
            assert b_mango["fallback_used"] is True
            assert "apple only" in b_mango["fallback_reason"].lower()
            assert b_mango["produce"] == "mango"
        finally:
            _stop_process(uv_proc)
            _stop_process(express_proc)
            gemini_stub.shutdown()


@requires_built_express
def test_express_groq_validation_and_end_to_end_grading() -> None:
    """Verify Groq Vision provider readiness, missing-key 503, and OpenAI-compatible grading."""
    groq_stub_port = _free_port()
    express_port = _free_port()
    jpg = _make_image_bytes("JPEG")

    stub_result = {
        "success": True,
        "ai_available": True,
        "produce": "apple",
        "quality_score": 91,
        "grade": "A",
        "ripeness": {"stage": "Ripe", "confidence": 0.94},
        "defects": [],
        "total_defect_area_percent": 0.0,
        "recommendation": "Premium retail",
        "model_confidence": 0.94,
        "explanation": "Clean, ripe apple with no visible surface defects.",
    }

    class LocalGroqStubHandler(BaseHTTPRequestHandler):
        def log_message(self, _fmt, *_args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = {
                "id": "chatcmpl-test-groq",
                "object": "chat.completion",
                "model": "qwen/qwen3.8-27b",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(stub_result),
                        },
                        "finish_reason": "stop",
                    }
                ],
            }
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

    # 1. Missing GROQ_API_KEY -> 503 AI_NOT_CONFIGURED
    with httpx.Client(trust_env=False, timeout=10.0) as client:
        proc_unconf = _start_express(
            express_port,
            {"ANALYSIS_PROVIDER": "groq", "GROQ_API_KEY": "YOUR_GROQ_API_KEY"},
            client,
        )
        try:
            base = f"http://127.0.0.1:{express_port}"
            h = client.get(f"{base}/api/health")
            assert h.status_code == 503
            assert h.json()["provider"] == "groq"
            assert h.json()["code"] == "AI_NOT_CONFIGURED"

            r = client.post(
                f"{base}/api/analyze",
                files={"image": ("apple.jpg", jpg, "image/jpeg")},
                data={"produce_type": "apple"},
            )
            assert r.status_code == 503
            assert r.json()["error"] == "AI_NOT_CONFIGURED"
        finally:
            _stop_process(proc_unconf)

    # 2. Configured GROQ_API_KEY -> 200 /api/health and 200 /api/analyze
    groq_stub = HTTPServer(("127.0.0.1", groq_stub_port), LocalGroqStubHandler)
    groq_thread = threading.Thread(target=groq_stub.serve_forever, daemon=True)
    groq_thread.start()

    with httpx.Client(trust_env=False, timeout=10.0) as client:
        proc_ok = _start_express(
            express_port,
            {
                "ANALYSIS_PROVIDER": "groq",
                "GROQ_API_KEY": "gsk_test_local_stub_key",
                "GROQ_MODEL": "qwen/qwen3.8-27b",
                "GROQ_API_BASE_URL": f"http://127.0.0.1:{groq_stub_port}",
            },
            client,
        )
        try:
            base = f"http://127.0.0.1:{express_port}"
            h_ok = client.get(f"{base}/api/health")
            assert h_ok.status_code == 200
            assert h_ok.json()["provider"] == "groq"
            assert h_ok.json()["ai_ready"] is True
            assert h_ok.json()["model"] == "qwen/qwen3.8-27b"

            r_ok = client.post(
                f"{base}/api/analyze",
                files={"image": ("apple.jpg", jpg, "image/jpeg")},
                data={"produce_type": "apple"},
            )
            assert r_ok.status_code == 200
            b_ok = r_ok.json()
            assert b_ok["success"] is True
            assert b_ok["provider"] == "groq"
            assert b_ok["model"] == "qwen/qwen3.8-27b"
            assert b_ok["grade"] == "A"
            assert b_ok["quality_score"] == 91
        finally:
            _stop_process(proc_ok)
            groq_stub.shutdown()

