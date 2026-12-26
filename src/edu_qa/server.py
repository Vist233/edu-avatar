"""HTTP server exposing OpenAI-compatible Q&A, feedback, tiny-zh-tts audio, and Web UI."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request
import uuid

from .engine import EduQAEngine
from .llm_client import BudgetExceededError, FallbackLLMClient
from .onboarding import AvatarOnboardingManager
from .prompts import split_for_streaming
from .tts import TinyZhTTSAdapter


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = REPO_ROOT / "data" / "interview_bank.json"
DEFAULT_WEB_PATH = REPO_ROOT / "web" / "index.html"
DEFAULT_LOG_PATH = REPO_ROOT / "logs" / "sessions.jsonl"
DEFAULT_UPLOADS_DIR = REPO_ROOT / "uploads"

ALLOWED_AVATAR_EXTS = {".mp4", ".mov", ".webm", ".jpg", ".jpeg", ".png"}
ALLOWED_BG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_UPLOAD_BYTES = 100 * 1024 * 1024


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
) -> type[BaseHTTPRequestHandler]:
    profile_path = uploads_dir / "active_profile.json"
    onboarding = AvatarOnboardingManager(uploads_dir=uploads_dir)
    lipsync_url = (remote_lipsync_url or os.environ.get("REMOTE_LIPSYNC_URL", "")).rstrip("/")

    def _read_profile() -> dict:
        if profile_path.is_file():
            try:
                return json.loads(profile_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                pass
        return {"avatar_url": "/assets/real_interviewer.jpg", "avatar_is_video": False, "background_url": None}

    def _write_profile(patch: dict) -> dict:
        prof = _read_profile()
        prof.update(patch)
        profile_path.parent.mkdir(parents=True, exist_ok=True)
        profile_path.write_text(json.dumps(prof, ensure_ascii=False, indent=2), encoding="utf-8")
        return prof

    class EduQAHandler(BaseHTTPRequestHandler):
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
            if self.path.startswith("/videos/"):
                name = Path(self.path[len("/videos/"):]).name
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
            if self.path == "/v1/profile":
                self._send_json(200, _read_profile())
                return

            if self.path == "/v1/avatars":
                self._send_json(200, {"avatars": onboarding.list_assets()})
                return

            if self.path.startswith("/uploads/"):
                parts = Path(self.path[len("/uploads/"):]).parts
                target = None
                if len(parts) == 2 and parts[0] in ("avatars", "backgrounds"):
                    target = uploads_dir / parts[0] / Path(parts[1]).name
                elif len(parts) == 3 and parts[0] == "assets":
                    target = uploads_dir / "assets" / Path(parts[1]).name / Path(parts[2]).name
                if target is not None and target.is_file():
                    body = target.read_bytes()
                    self.send_response(200)
                    self._send_cors()
                    self.send_header("Content-Type", _mime_for_path(target))
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self._send_json(404, {"error": "upload_not_found"})
                return

            if self.path.startswith("/assets/"):
                name = Path(self.path[len("/assets/"):]).name
                asset = REPO_ROOT / "assets" / name
                if asset.is_file():
                    suffix = asset.suffix.lower()
                    ctype = (
                        "image/png"
                        if suffix == ".png"
                        else ("image/jpeg" if suffix in (".jpg", ".jpeg") else "application/octet-stream")
                    )
                    body = asset.read_bytes()
                    self.send_response(200)
                    self._send_cors()
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self._send_json(404, {"error": "asset_not_found"})
                return

            if self.path.startswith("/videos/"):
                name = Path(self.path[len("/videos/"):]).name
                vid = REPO_ROOT / "artifacts" / "qa_pack" / "videos" / name
                if vid.is_file():
                    body = vid.read_bytes()
                    self.send_response(200)
                    self._send_cors()
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self._send_json(404, {"error": "video_not_found"})
                return

            if self.path in ("/", "/index.html"):
                if web_path.is_file():
                    body = web_path.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self._send_json(404, {"error": "web_ui_missing"})
                return

            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "items": len(engine.items),
                        "tts_available": tts.is_available(),
                        "nokey_base_url": engine.llm_client.nokey_base_url,
                        "deepseek_fallback_configured": bool(engine.llm_client.deepseek_api_key),
                        "deepseek_spent_usd": round(engine.llm_client.spent_usd, 6),
                        "deepseek_budget_usd": engine.llm_client.max_budget_usd,
                        "remote_lipsync_connected": bool(lipsync_url),
                        "remote_lipsync_url": lipsync_url or None,
                    },
                )
                return

            if self.path == "/v1/models":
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

            if self.path == "/v1/questions":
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
            length = int(self.headers.get("Content-Length", "0"))
            if self.path in ("/v1/upload/avatar", "/v1/upload/background", "/v1/avatar/onboard"):
                if length <= 0 or length > MAX_UPLOAD_BYTES:
                    self._send_json(400, {"error": "invalid_upload_size", "max_bytes": MAX_UPLOAD_BYTES})
                    return
                is_onboard = self.path == "/v1/avatar/onboard"
                is_avatar = self.path.endswith("/avatar") or is_onboard
                kind = "avatars" if is_avatar else "backgrounds"
                allowed = ALLOWED_AVATAR_EXTS if is_avatar else ALLOWED_BG_EXTS
                raw_name = self.headers.get("X-Filename", "custom.mp4" if is_avatar else "custom_bg.jpg")
                fname = _safe_filename(raw_name, "custom.mp4" if is_avatar else "custom_bg.jpg")
                ext = Path(fname).suffix.lower()
                if ext not in allowed:
                    self._send_json(400, {"error": "unsupported_extension", "allowed": sorted(allowed)})
                    return
                raw_bytes = self.rfile.read(length)
                dst_dir = uploads_dir / kind
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / fname
                dst.write_bytes(raw_bytes)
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
                    self._send_json(200, {"ok": True, "asset": asset.__dict__, "profile": prof})
                    return
                if is_avatar:
                    prof = _write_profile(
                        {
                            "avatar_url": url,
                            "avatar_path": str(dst),
                            "avatar_is_video": ext in {".mp4", ".mov", ".webm"},
                        }
                    )
                else:
                    prof = _write_profile({"background_url": url, "background_path": str(dst)})
                self._send_json(200, {"ok": True, "url": url, "bytes": len(raw_bytes), "profile": prof})
                return

            raw_body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            try:
                data = json.loads(raw_body)
            except json.JSONDecodeError:
                self._send_json(400, {"error": "invalid_json"})
                return

            if self.path == "/v1/chat/completions":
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

                created = int(time.time())
                completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"

                if data.get("stream"):
                    self.send_response(200)
                    self._send_cors()
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    segments = split_for_streaming(qa_res.answer)
                    for idx, seg in enumerate(segments):
                        delta = {"content": seg}
                        if idx == 0:
                            delta["role"] = "assistant"
                        chunk = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                        }
                        self.wfile.write(
                            f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8")
                        )
                        self.wfile.flush()
                    done_chunk = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                    self.wfile.write(
                        f"data: {json.dumps(done_chunk, ensure_ascii=False)}\n\n".encode("utf-8")
                    )
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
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

            if self.path == "/v1/feedback":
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

            if self.path == "/v1/render_lipsync":
                if not lipsync_url:
                    self._send_json(503, {"error": "remote_lipsync_not_configured"})
                    return
                text = str(data.get("text", "")).strip()
                if not text:
                    self._send_json(400, {"error": "empty_text"})
                    return
                try:
                    tts_res = tts.synthesize(text)
                    req = urllib.request.Request(
                        url=f"{lipsync_url}/render",
                        data=tts_res.wav_bytes,
                        headers={"Content-Type": "audio/wav"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=120) as resp:
                        mp4_bytes = resp.read()
                except Exception as exc:
                    self._send_json(502, {"error": "remote_lipsync_failed", "detail": str(exc)})
                    return
                self.send_response(200)
                self._send_cors()
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Content-Length", str(len(mp4_bytes)))
                self.end_headers()
                self.wfile.write(mp4_bytes)
                return

            if self.path == "/v1/tts":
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
    server = ThreadingHTTPServer((args.host, args.port), build_handler(engine, tts))
    print(
        f"edu-avatar server listening on http://{args.host}:{args.port} "
        f"(items={len(engine.items)}, tts={tts.is_available()}, remote={not args.offline})"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
