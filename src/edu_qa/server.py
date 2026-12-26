"""HTTP server exposing OpenAI-compatible Q&A, feedback, tiny-zh-tts audio, and Web UI."""

from __future__ import annotations

import argparse
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import shutil
import ssl
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import wave

import numpy as np

from .asr import ALLOWED_AUDIO_EXTS, ASRAdapter, MAX_AUDIO_BYTES
from .engine import EduQAEngine
from .llm_client import BudgetExceededError, FallbackLLMClient
from .onboarding import AvatarOnboardingManager
from .tts import TinyZhTTSAdapter


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = REPO_ROOT / "data" / "interview_bank.json"
DEFAULT_WEB_PATH = REPO_ROOT / "web" / "index.html"
DEFAULT_LOG_PATH = REPO_ROOT / "logs" / "sessions.jsonl"
DEFAULT_UPLOADS_DIR = REPO_ROOT / "uploads"

ALLOWED_AVATAR_EXTS = {".mp4", ".mov", ".webm", ".jpg", ".jpeg", ".png"}
ALLOWED_BG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
MAX_JSON_BYTES = 2 * 1024 * 1024  # 2 MB cap for JSON API bodies
SOCKET_TIMEOUT_SEC = 30.0

PRESET_BACKGROUNDS: dict[str, dict[str, str]] = {
    "office": {
        "name": "现代极简办公室",
        "url": "https://images.unsplash.com/photo-1497366216548-37526070297c?w=1024&q=85",
    },
    "boardroom": {
        "name": "玻璃会议室",
        "url": "https://images.unsplash.com/photo-1497366811353-6870744d04b2?w=1024&q=85",
    },
    "study": {
        "name": "暖光书房",
        "url": "https://images.unsplash.com/photo-1524758631624-e2822e304c36?w=1024&q=85",
    },
}


def _downsample_wav_to_16k(wav_bytes: bytes) -> bytes:
    """Downsample 24kHz/48kHz PCM WAV to 16kHz mono to cut tunnel upload size by ~33%."""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
        if sw != 2 or sr <= 16000:
            return wav_bytes
        arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
        if ch > 1:
            arr = arr.reshape(-1, ch).mean(axis=1)
        new_len = max(1, int(round(len(arr) * 16000.0 / sr)))
        x_old = np.linspace(0.0, 1.0, len(arr), endpoint=False)
        x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
        resampled = np.interp(x_new, x_old, arr).clip(-32768, 32767).astype(np.int16)
        out = io.BytesIO()
        with wave.open(out, "wb") as out_wf:
            out_wf.setnchannels(1)
            out_wf.setsampwidth(2)
            out_wf.setframerate(16000)
            out_wf.writeframes(resampled.tobytes())
        return out.getvalue()
    except Exception:
        return wav_bytes


class _KeepAliveGPUClient:
    """Thread-safe HTTP/1.1 Keep-Alive client for low-latency remote GPU worker calls."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")
        parsed = urllib.parse.urlsplit(self.base_url)
        self.scheme = parsed.scheme or "http"
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or (443 if self.scheme == "https" else 80)
        self.is_local = self.host in {"127.0.0.1", "localhost"}
        self._lock = threading.Lock()
        self._conn: http.client.HTTPConnection | None = None

    def _get_conn(self, timeout: float) -> tuple[http.client.HTTPConnection, bool]:
        reused = self._conn is not None
        if self._conn is None:
            if self.scheme == "https":
                self._conn = http.client.HTTPSConnection(
                    self.host, self.port, timeout=timeout, context=ssl.create_default_context()
                )
            else:
                self._conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        else:
            self._conn.timeout = timeout
            if self._conn.sock is not None:
                self._conn.sock.settimeout(timeout)
        return self._conn, reused

    def get(self, path: str, timeout: float = 30.0) -> tuple[int, dict[str, str], bytes]:
        has_proxy = bool(os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY") or os.environ.get("all_proxy") or os.environ.get("ALL_PROXY"))
        if not self.is_local and has_proxy:
            with urllib.request.urlopen(f"{self.base_url}{path}", timeout=timeout) as resp:
                return resp.status, dict(resp.headers.items()), resp.read()
        with self._lock:
            for attempt in range(2):
                conn, reused = self._get_conn(timeout)
                try:
                    conn.request("GET", path, headers={"Connection": "keep-alive"})
                    resp = conn.getresponse()
                    body = resp.read()
                    hdrs = dict(resp.getheaders())
                    if resp.will_close:
                        try:
                            conn.close()
                        except Exception:
                            pass
                        self._conn = None
                    return resp.status, hdrs, body
                except (http.client.RemoteDisconnected, BrokenPipeError, ConnectionResetError):
                    if self._conn is not None:
                        try:
                            self._conn.close()
                        except Exception:
                            pass
                        self._conn = None
                    if not reused or attempt == 1:
                        raise
                except Exception:
                    if self._conn is not None:
                        try:
                            self._conn.close()
                        except Exception:
                            pass
                        self._conn = None
                    raise
            raise RuntimeError("GPU worker GET failed")

    def post(self, path: str, data: bytes, headers: dict[str, str], timeout: float = 60.0) -> tuple[int, dict[str, str], bytes]:
        # If non-local and proxy env is configured, fall back to urllib so system proxy works seamlessly
        has_proxy = bool(os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY") or os.environ.get("all_proxy") or os.environ.get("ALL_PROXY"))
        if not self.is_local and has_proxy:
            req = urllib.request.Request(url=f"{self.base_url}{path}", data=data, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, dict(resp.headers.items()), resp.read()

        req_headers = {"Connection": "keep-alive", "Content-Length": str(len(data)), **headers}
        with self._lock:
            for attempt in range(2):
                conn, reused = self._get_conn(timeout)
                try:
                    conn.request("POST", path, body=data, headers=req_headers)
                    resp = conn.getresponse()
                    body = resp.read()
                    hdrs = dict(resp.getheaders())
                    if resp.will_close:
                        try:
                            conn.close()
                        except Exception:
                            pass
                        self._conn = None
                    return resp.status, hdrs, body
                except (http.client.RemoteDisconnected, BrokenPipeError, ConnectionResetError):
                    if self._conn is not None:
                        try:
                            self._conn.close()
                        except Exception:
                            pass
                        self._conn = None
                    if not reused or attempt == 1:
                        raise
                except Exception:
                    if self._conn is not None:
                        try:
                            self._conn.close()
                        except Exception:
                            pass
                        self._conn = None
                    raise
            raise RuntimeError("GPU worker request failed")


def _safe_filename(raw_name: str, fallback: str) -> str:
    base = Path(raw_name or fallback).name
    cleaned = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in base)
    return cleaned or fallback


def _mime_for_path(path: Path) -> str:
    ext = path.suffix.lower()
    return {
        ".mp4": "video/mp4",
        ".mov": "video/quicktime",
        ".webm": "video/webm",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }.get(ext, "application/octet-stream")


def build_handler(
    engine: EduQAEngine,
    tts: TinyZhTTSAdapter,
    web_path: Path = DEFAULT_WEB_PATH,
    uploads_dir: Path = DEFAULT_UPLOADS_DIR,
    remote_lipsync_url: str | None = None,
    asr: ASRAdapter | None = None,
) -> type[BaseHTTPRequestHandler]:
    profile_path = uploads_dir / "active_profile.json"
    profile_lock = threading.Lock()
    onboarding = AvatarOnboardingManager(uploads_dir=uploads_dir)
    asr_adapter = asr if asr is not None else ASRAdapter()
    lipsync_url = (remote_lipsync_url or os.environ.get("REMOTE_LIPSYNC_URL", "")).rstrip("/")
    gpu_client = _KeepAliveGPUClient(lipsync_url) if lipsync_url else None

    def _sync_gpu_avatar(avatar_file: Path, filename: str) -> bool:
        if gpu_client is None or not avatar_file.is_file():
            return False
        try:
            status, _, _ = gpu_client.post(
                "/set_avatar",
                avatar_file.read_bytes(),
                {"Content-Type": "application/octet-stream", "X-Filename": filename},
                timeout=120.0,
            )
            return status == 200
        except Exception:
            return False

    def _sync_gpu_background(bg_bytes: bytes) -> bool:
        if gpu_client is None:
            return False
        try:
            status, _, _ = gpu_client.post(
                "/set_background",
                bg_bytes,
                {"Content-Type": "image/jpeg"},
                timeout=20.0,
            )
            return status == 200
        except Exception:
            return False

    def _public_profile(prof: dict) -> dict:
        return {k: v for k, v in prof.items() if not k.endswith("_path")}

    def _read_profile() -> dict:
        with profile_lock:
            if profile_path.is_file():
                try:
                    return json.loads(profile_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    pass
            return {"avatar_url": "/assets/real_interviewer.jpg", "avatar_is_video": False, "background_url": None}

    def _write_profile(patch: dict) -> dict:
        with profile_lock:
            prof = {"avatar_url": "/assets/real_interviewer.jpg", "avatar_is_video": False, "background_url": None}
            if profile_path.is_file():
                try:
                    prof.update(json.loads(profile_path.read_text(encoding="utf-8")))
                except json.JSONDecodeError:
                    pass
            prof.update(patch)
            profile_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(dir=str(profile_path.parent), suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(prof, fh, ensure_ascii=False, indent=2)
                os.replace(tmp_name, profile_path)
            except BaseException:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
            return prof

    class EduQAHandler(BaseHTTPRequestHandler):
        def setup(self) -> None:
            super().setup()
            try:
                self.connection.settimeout(SOCKET_TIMEOUT_SEC)
            except Exception:
                pass

        def _req_path(self) -> str:
            return urllib.parse.urlsplit(self.path).path

        def _stream_file(self, target: Path, content_type: str) -> None:
            size = target.stat().st_size
            self.send_response(200)
            self._send_cors()
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(size))
            self.end_headers()
            with target.open("rb") as fh:
                shutil.copyfileobj(fh, self.wfile, length=65536)
        def _send_cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, HEAD, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Filename")

        def _send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self._send_cors()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(204)
            self._send_cors()
            self.end_headers()

        def do_HEAD(self) -> None:  # noqa: N802
            req_path = self._req_path()
            if req_path.startswith("/videos/"):
                name = Path(req_path[len("/videos/"):]).name
                vid = REPO_ROOT / "artifacts" / "qa_pack" / "videos" / name
                if vid.is_file():
                    self.send_response(200)
                    self._send_cors()
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Content-Length", str(vid.stat().st_size))
                    self.end_headers()
                    return
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(404)
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            req_path = self._req_path()
            if req_path == "/v1/gpu_idle_video":
                if gpu_client is None:
                    self._send_json(404, {"error": "remote_lipsync_not_configured"})
                    return
                try:
                    status, _, mp4_bytes = gpu_client.get("/idle_video", timeout=30.0)
                    if status != 200:
                        raise RuntimeError(f"GPU worker returned HTTP {status}")
                except Exception as exc:
                    self._send_json(502, {"error": "gpu_idle_video_failed", "detail": str(exc)})
                    return
                self.send_response(200)
                self._send_cors()
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Content-Length", str(len(mp4_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(mp4_bytes)
                return

            if req_path == "/v1/profile":
                self._send_json(200, _public_profile(_read_profile()))
                return

            if req_path == "/v1/avatars":
                self._send_json(200, {"avatars": onboarding.list_assets()})
                return

            if req_path.startswith("/uploads/"):
                rel = req_path[len("/uploads/"):]
                parts = Path(rel).parts
                target = None
                if len(parts) == 2 and parts[0] in ("avatars", "backgrounds"):
                    target = (uploads_dir / parts[0] / Path(parts[1]).name).resolve()
                elif len(parts) == 3 and parts[0] == "assets":
                    target = (uploads_dir / "assets" / Path(parts[1]).name / Path(parts[2]).name).resolve()
                try:
                    uploads_root = uploads_dir.resolve()
                    is_inside = target is not None and target.is_relative_to(uploads_root)
                except Exception:
                    is_inside = False
                if is_inside and target is not None and target.is_file():
                    self._stream_file(target, _mime_for_path(target))
                    return
                self._send_json(404, {"error": "upload_not_found"})
                return

            if req_path.startswith("/assets/"):
                name = Path(req_path[len("/assets/"):]).name
                asset = REPO_ROOT / "assets" / name
                if asset.is_file():
                    suffix = asset.suffix.lower()
                    ctype = (
                        "image/png"
                        if suffix == ".png"
                        else ("image/jpeg" if suffix in (".jpg", ".jpeg") else "application/octet-stream")
                    )
                    self._stream_file(asset, ctype)
                    return
                self._send_json(404, {"error": "asset_not_found"})
                return

            if req_path.startswith("/videos/"):
                name = Path(req_path[len("/videos/"):]).name
                vid = REPO_ROOT / "artifacts" / "qa_pack" / "videos" / name
                if vid.is_file():
                    self._stream_file(vid, "video/mp4")
                    return
                self._send_json(404, {"error": "video_not_found"})
                return

            if req_path in ("/", "/index.html"):
                if web_path.is_file():
                    self._stream_file(web_path, "text/html; charset=utf-8")
                    return
                self._send_json(404, {"error": "web_ui_missing"})
                return

            if req_path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "items": len(engine.items),
                        "tts_available": tts.is_available(),
                        "asr_available": asr_adapter.is_available(),
                        "asr_backend": asr_adapter.backend_name(),
                        "nokey_base_url": engine.llm_client.nokey_base_url,
                        "deepseek_fallback_configured": bool(engine.llm_client.deepseek_api_key),
                        "deepseek_spent_usd": round(engine.llm_client.spent_usd, 6),
                        "deepseek_budget_usd": engine.llm_client.max_budget_usd,
                        "remote_lipsync_connected": bool(lipsync_url),
                        "remote_lipsync_url": lipsync_url or None,
                    },
                )
                return

            if req_path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {"id": "edu-qa-short", "object": "model", "owned_by": "edu-avatar"},
                            {"id": "edu-qa-medium", "object": "model", "owned_by": "edu-avatar"},
                            {"id": "edu-qa-detailed", "object": "model", "owned_by": "edu-avatar"},
                        ],
                    },
                )
                return

            if req_path == "/v1/questions":
                self._send_json(
                    200,
                    {
                        "questions": [
                            {
                                "id": it.id,
                                "topic": it.topic,
                                "company_tags": list(it.company_tags),
                                "question": it.question,
                                "interviewer_intent": it.interviewer_intent,
                                "key_points": list(it.key_points),
                                "follow_up": it.follow_up,
                            }
                            for it in engine.items
                        ]
                    },
                )
                return

            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            req_path = self._req_path()
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "invalid_content_length"})
                return
            if length < 0:
                self._send_json(400, {"error": "invalid_content_length"})
                return

            if req_path == "/v1/asr":
                if length <= 0 or length > MAX_AUDIO_BYTES:
                    self._send_json(400, {"error": "invalid_audio_size", "max_bytes": MAX_AUDIO_BYTES})
                    return
                if not asr_adapter.is_available():
                    self._send_json(503, {"error": "asr_unavailable"})
                    return
                fname = _safe_filename(self.headers.get("X-Filename", "audio.webm"), "audio.webm")
                ext = Path(fname).suffix.lower() or ".webm"
                if ext not in ALLOWED_AUDIO_EXTS:
                    self._send_json(400, {"error": "unsupported_audio_extension", "allowed": sorted(ALLOWED_AUDIO_EXTS)})
                    return
                raw_audio = self.rfile.read(length)
                try:
                    res = asr_adapter.transcribe_bytes(raw_audio, filename=fname)
                except ValueError as exc:
                    self._send_json(422, {"error": "invalid_audio", "detail": str(exc)})
                    return
                except Exception as exc:
                    self._send_json(502, {"error": "asr_failed", "detail": str(exc)})
                    return
                self._send_json(
                    200,
                    {
                        "text": res.text,
                        "backend": res.backend,
                        "elapsed_ms": res.elapsed_ms,
                    },
                )
                return

            if req_path in ("/v1/upload/avatar", "/v1/upload/background", "/v1/avatar/onboard"):
                if length <= 0 or length > MAX_UPLOAD_BYTES:
                    self._send_json(400, {"error": "invalid_upload_size", "max_bytes": MAX_UPLOAD_BYTES})
                    return
                is_onboard = req_path == "/v1/avatar/onboard"
                is_avatar = req_path.endswith("/avatar") or is_onboard
                kind = "avatars" if is_avatar else "backgrounds"
                allowed = ALLOWED_AVATAR_EXTS if is_avatar else ALLOWED_BG_EXTS
                raw_name = urllib.parse.unquote(
                    self.headers.get("X-Filename", "custom.mp4" if is_avatar else "custom_bg.jpg")
                )
                fname = _safe_filename(raw_name, "custom.mp4" if is_avatar else "custom_bg.jpg")
                ext = Path(fname).suffix.lower()
                if ext not in allowed:
                    self._send_json(400, {"error": "unsupported_extension", "allowed": sorted(allowed)})
                    return
                raw_bytes = self.rfile.read(length)
                dst_dir = uploads_dir / kind
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / fname
                fd, tmp_up = tempfile.mkstemp(dir=str(dst_dir), suffix=".part")
                try:
                    with os.fdopen(fd, "wb") as fh:
                        fh.write(raw_bytes)
                    os.replace(tmp_up, dst)
                except BaseException:
                    try:
                        os.unlink(tmp_up)
                    except OSError:
                        pass
                    raise
                url = f"/uploads/{kind}/{fname}"
                if is_onboard:
                    try:
                        asset = onboarding.onboard(dst, background_url=_read_profile().get("background_url"))
                    except Exception as exc:
                        self._send_json(422, {"error": "onboarding_failed", "detail": str(exc)})
                        return
                    prof = _write_profile(
                        {
                            "avatar_id": asset.avatar_id,
                            "avatar_url": asset.idle_loop_url,
                            "avatar_path": asset.idle_loop_path,
                            "avatar_is_video": True,
                            "source_type": asset.source_type,
                            "driver_mode": asset.driver_mode,
                        }
                    )
                    gpu_synced = _sync_gpu_avatar(Path(asset.idle_loop_path), f"{asset.avatar_id}.mp4")
                    self._send_json(
                        200,
                        {"ok": True, "gpu_synced": gpu_synced, "asset": asset.__dict__, "profile": _public_profile(prof)},
                    )
                    return
                if is_avatar:
                    prof = _write_profile(
                        {
                            "avatar_url": url,
                            "avatar_path": str(dst),
                            "avatar_is_video": ext in {".mp4", ".mov", ".webm"},
                        }
                    )
                    gpu_synced = _sync_gpu_avatar(dst, fname)
                else:
                    prof = _write_profile({"background_url": url, "background_path": str(dst)})
                    gpu_synced = _sync_gpu_background(raw_bytes)
                self._send_json(
                    200,
                    {"ok": True, "gpu_synced": gpu_synced, "url": url, "bytes": len(raw_bytes), "profile": _public_profile(prof)},
                )
                return

            if length > MAX_JSON_BYTES:
                self._send_json(413, {"error": "payload_too_large", "max_bytes": MAX_JSON_BYTES})
                return
            try:
                raw_body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                data = json.loads(raw_body)
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(400, {"error": "invalid_json"})
                return

            if req_path == "/v1/chat/completions":
                messages = data.get("messages", [])
                user_msg = ""
                for msg in reversed(messages):
                    if msg.get("role") == "user":
                        content = msg.get("content", "")
                        user_msg = content if isinstance(content, str) else str(content)
                        break

                model_name = str(data.get("model", "edu-qa-medium"))
                explicit_length = data.get("length")
                if not explicit_length:
                    if model_name.endswith("-short"):
                        explicit_length = "short"
                    elif model_name.endswith("-detailed"):
                        explicit_length = "detailed"
                    elif model_name.endswith("-medium"):
                        explicit_length = "medium"

                include_follow_up = bool(data.get("include_follow_up", False))
                strict_kb = data.get("strict_kb")

                created = int(time.time())
                completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"

                if data.get("stream"):
                    stream_iter = None
                    try:
                        stream_iter = engine.answer_question_stream(
                            user_msg,
                            length=explicit_length,
                            include_follow_up=include_follow_up,
                            strict_kb=strict_kb,
                        )
                        first_chunk = next(stream_iter, None)
                    except BudgetExceededError as exc:
                        if stream_iter is not None and callable(getattr(stream_iter, "close", None)):
                            stream_iter.close()
                        self._send_json(402, {"error": "budget_exceeded", "detail": str(exc)})
                        return

                    last_meta: dict | None = None
                    try:
                        try:
                            self.send_response(200)
                            self._send_cors()
                            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                            self.send_header("Cache-Control", "no-cache")
                            self.end_headers()
                        except (BrokenPipeError, ConnectionResetError):
                            return

                        def _write_sse(payload_bytes: bytes) -> bool:
                            try:
                                self.wfile.write(payload_bytes)
                                self.wfile.flush()
                                return True
                            except (BrokenPipeError, ConnectionResetError):
                                return False

                        def _emit(ch) -> bool:
                            nonlocal last_meta
                            delta = {"content": ch.text}
                            if ch.is_first:
                                delta["role"] = "assistant"
                            last_meta = {
                                "matched": ch.matched,
                                "item_id": ch.item_id,
                                "topic": ch.topic,
                                "length": ch.length,
                                "provider": ch.provider,
                                "model": ch.model,
                                "confidence": ch.confidence,
                                "follow_up": ch.follow_up,
                                "key_points": list(ch.key_points),
                                "mode": ch.mode,
                            }
                            chunk = {
                                "id": completion_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                                "edu_qa_meta": last_meta if ch.is_first else None,
                            }
                            return _write_sse(
                                f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8")
                            )

                        if first_chunk is not None:
                            if not _emit(first_chunk):
                                return
                            for ch in stream_iter:
                                if not _emit(ch):
                                    return

                        done_chunk = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                            "edu_qa_meta": last_meta,
                        }
                        if _write_sse(
                            f"data: {json.dumps(done_chunk, ensure_ascii=False)}\n\n".encode("utf-8")
                        ):
                            _write_sse(b"data: [DONE]\n\n")
                    except Exception:
                        pass
                    finally:
                        if stream_iter is not None:
                            close_fn = getattr(stream_iter, "close", None)
                            if callable(close_fn):
                                close_fn()
                    return

                try:
                    qa_res = engine.answer_question(
                        user_msg,
                        length=explicit_length,
                        include_follow_up=include_follow_up,
                        strict_kb=strict_kb,
                    )
                except BudgetExceededError as exc:
                    self._send_json(402, {"error": "budget_exceeded", "detail": str(exc)})
                    return

                self._send_json(
                    200,
                    {
                        "id": completion_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": model_name,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": qa_res.answer},
                                "finish_reason": "stop",
                            }
                        ],
                        "edu_qa_meta": {
                            "matched": qa_res.matched,
                            "item_id": qa_res.item_id,
                            "topic": qa_res.topic,
                            "length": qa_res.length,
                            "provider": qa_res.provider,
                            "model": qa_res.model,
                            "confidence": qa_res.confidence,
                            "estimated_cost_usd": qa_res.estimated_cost_usd,
                            "follow_up": qa_res.follow_up,
                            "key_points": list(qa_res.key_points),
                            "mode": qa_res.mode,
                        },
                    },
                )
                return

            if req_path == "/v1/feedback":
                item_id = str(data.get("item_id", ""))
                learner_answer = str(data.get("learner_answer", ""))
                try:
                    fb = engine.evaluate_learner_answer(item_id, learner_answer)
                except KeyError as exc:
                    self._send_json(404, {"error": str(exc)})
                    return
                except BudgetExceededError as exc:
                    self._send_json(402, {"error": "budget_exceeded", "detail": str(exc)})
                    return
                self._send_json(
                    200,
                    {
                        "item_id": fb.item_id,
                        "score": fb.score,
                        "covered_points": list(fb.covered_points),
                        "missing_points": list(fb.missing_points),
                        "feedback_text": fb.feedback_text,
                        "provider": fb.provider,
                        "follow_up": fb.follow_up,
                    },
                )
                return

            if req_path == "/v1/preset_background":
                preset_id = str(data.get("preset", "")).strip()
                if preset_id not in PRESET_BACKGROUNDS:
                    self._send_json(400, {"error": "unknown_preset", "available": sorted(PRESET_BACKGROUNDS.keys())})
                    return
                bg_dir = uploads_dir / "backgrounds"
                bg_dir.mkdir(parents=True, exist_ok=True)
                bg_file = bg_dir / f"preset_{preset_id}.jpg"
                try:
                    if not bg_file.is_file() or bg_file.stat().st_size < 1024:
                        with urllib.request.urlopen(PRESET_BACKGROUNDS[preset_id]["url"], timeout=15.0) as dl_resp:
                            dl_bytes = dl_resp.read(15 * 1024 * 1024)
                        if len(dl_bytes) < 1024:
                            raise RuntimeError("Downloaded preset background is empty or truncated")
                        fd, tmp_bg = tempfile.mkstemp(dir=str(bg_dir), suffix=".part")
                        try:
                            with os.fdopen(fd, "wb") as fh:
                                fh.write(dl_bytes)
                            os.replace(tmp_bg, bg_file)
                        except BaseException:
                            Path(tmp_bg).unlink(missing_ok=True)
                            raise
                    bg_bytes = bg_file.read_bytes()
                except Exception as exc:
                    self._send_json(502, {"error": "preset_download_failed", "detail": str(exc)})
                    return
                url = f"/uploads/backgrounds/preset_{preset_id}.jpg"
                prof = _write_profile({"background_url": url, "background_path": str(bg_file), "background_preset": preset_id})
                gpu_synced = _sync_gpu_background(bg_bytes)
                self._send_json(
                    200,
                    {"ok": True, "preset": preset_id, "name": PRESET_BACKGROUNDS[preset_id]["name"], "url": url, "gpu_synced": gpu_synced, "profile": _public_profile(prof)},
                )
                return

            if req_path == "/v1/render_lipsync":
                if gpu_client is None:
                    self._send_json(503, {"error": "remote_lipsync_not_configured"})
                    return
                text = str(data.get("text", "")).strip()
                if not text:
                    self._send_json(400, {"error": "empty_text"})
                    return
                try:
                    tts_res = tts.synthesize(text)
                    wav_16k = _downsample_wav_to_16k(tts_res.wav_bytes)
                    status, hdrs, mp4_bytes = gpu_client.post(
                        "/render_chunk",
                        wav_16k,
                        {"Content-Type": "audio/wav"},
                        timeout=60.0,
                    )
                    if status != 200:
                        raise RuntimeError(f"GPU worker returned HTTP {status}")
                    hdrs_l = {k.lower(): v for k, v in hdrs.items()}
                    render_fps = hdrs_l.get("x-render-fps", "")
                    render_ms = hdrs_l.get("x-render-ms", "")
                    render_engine = hdrs_l.get("x-engine", "")
                    lipsync_real = hdrs_l.get("x-lipsync-real", "false")
                except Exception as exc:
                    self._send_json(502, {"error": "remote_lipsync_failed", "detail": str(exc)})
                    return
                self.send_response(200)
                self._send_cors()
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Content-Length", str(len(mp4_bytes)))
                if render_fps:
                    self.send_header("X-Render-FPS", render_fps)
                if render_ms:
                    self.send_header("X-Render-Ms", render_ms)
                if render_engine:
                    self.send_header("X-Engine", render_engine)
                self.send_header("X-LipSync-Real", lipsync_real)
                self.end_headers()
                self.wfile.write(mp4_bytes)
                return

            if req_path == "/v1/tts":
                text = str(data.get("text", "")).strip()
                if not text:
                    self._send_json(400, {"error": "empty_text"})
                    return
                try:
                    res = tts.synthesize(text)
                except Exception as exc:
                    self._send_json(503, {"error": "tts_unavailable", "detail": str(exc)})
                    return
                self.send_response(200)
                self._send_cors()
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(res.wav_bytes)))
                self.send_header("X-TTS-Backend", res.backend)
                self.send_header("X-TTS-Duration", str(res.duration_sec))
                self.send_header("X-TTS-Elapsed", str(res.elapsed_sec))
                self.end_headers()
                self.wfile.write(res.wav_bytes)
                return

            self._send_json(404, {"error": "not_found"})

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    return EduQAHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Run edu-avatar Q&A + TTS + Web UI server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH))
    parser.add_argument("--uploads-dir", default=str(DEFAULT_UPLOADS_DIR))
    parser.add_argument("--offline", action="store_true", help="Disable remote nokey/DeepSeek calls")
    parser.add_argument("--max-budget-usd", type=float, default=1.0)
    args = parser.parse_args()

    llm_client = FallbackLLMClient(
        max_budget_usd=args.max_budget_usd,
        enable_remote=not args.offline,
    )
    engine = EduQAEngine.from_json(
        args.data,
        llm_client=llm_client,
        log_path=DEFAULT_LOG_PATH,
    )
    tts = TinyZhTTSAdapter()
    asr = ASRAdapter()
    server = ThreadingHTTPServer(
        (args.host, args.port),
        build_handler(engine, tts, uploads_dir=Path(args.uploads_dir), asr=asr),
    )
    print(
        f"edu-avatar server listening on http://{args.host}:{args.port} "
        f"(items={len(engine.items)}, tts={tts.is_available()}, asr={asr.backend_name()}, remote={not args.offline})"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
