"""Minimal OpenAI-compatible HTTP server for plugging EduQAEngine into voice/avatar pipelines."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import time
import uuid

from .engine import EduQAEngine


DEFAULT_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "sample_curriculum.json"


def build_handler(engine: EduQAEngine) -> type[BaseHTTPRequestHandler]:
    class EduQAHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "items": len(engine.items)})
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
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

                qa_res = engine.answer_question(user_msg)
                created = int(time.time())
                completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"

                if data.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    chunk = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": data.get("model", "edu-qa-local"),
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "content": qa_res.answer},
                                "finish_reason": None,
                            }
                        ],
                    }
                    done_chunk = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": data.get("model", "edu-qa-local"),
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.write(f"data: {json.dumps(done_chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return

                self._send_json(
                    200,
                    {
                        "id": completion_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": data.get("model", "edu-qa-local"),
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
                            "confidence": qa_res.confidence,
                            "mode": qa_res.mode,
                        },
                    },
                )
                return

            if self.path == "/v1/feedback":
                item_id = data.get("item_id", "")
                learner_answer = data.get("learner_answer", "")
                try:
                    fb = engine.evaluate_learner_answer(item_id, learner_answer)
                except KeyError as exc:
                    self._send_json(404, {"error": str(exc)})
                    return
                self._send_json(
                    200,
                    {
                        "item_id": fb.item_id,
                        "score": fb.score,
                        "covered_points": list(fb.covered_points),
                        "missing_points": list(fb.missing_points),
                        "feedback_text": fb.feedback_text,
                    },
                )
                return

            self._send_json(404, {"error": "not_found"})

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    return EduQAHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local EduQA OpenAI-compatible server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH))
    args = parser.parse_args()

    engine = EduQAEngine.from_json(args.data)
    server = ThreadingHTTPServer((args.host, args.port), build_handler(engine))
    print(f"EduQA server listening on http://{args.host}:{args.port} ({len(engine.items)} items)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
