#!/usr/bin/env python3
"""dev-base real-artifact E2E verifier: drives the real edu_qa.server over live HTTP."""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> None:
    port = pick_free_port()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    proc = subprocess.Popen(
        [sys.executable, "-m", "edu_qa.server", "--host", "127.0.0.1", "--port", str(port), "--offline"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = f"http://127.0.0.1:{port}"

    try:
        # 1. Wait for /health
        health = None
        for _ in range(30):
            try:
                with opener.open(f"{base}/health", timeout=2) as r:
                    health = json.loads(r.read().decode("utf-8"))
                    break
            except Exception:
                time.sleep(0.15)
        assert health and health["status"] == "ok", f"Health failed: {health}"

        # 2. Verify Web UI HTML loads and has NO cartoon canvas / subtitle bar
        with opener.open(f"{base}/", timeout=5) as r:
            html = r.read().decode("utf-8")
        assert "interviewerVideo" in html and "avatarCanvas" not in html, "Web UI contract mismatch"

        # 3. Verify length control across short / medium / detailed over real HTTP
        lens = {}
        for length in ("short", "medium", "detailed"):
            req = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps(
                    {
                        "model": f"edu-qa-{length}",
                        "length": length,
                        "messages": [{"role": "user", "content": "什么是 MCP 协议？它和传统 Function Calling 有什么本质不同？"}],
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with opener.open(req, timeout=5) as r:
                body = json.loads(r.read().decode("utf-8"))
            ans = body["choices"][0]["message"]["content"]
            lens[length] = len(ans)
            assert "**" not in ans and "##" not in ans, f"Markdown leaked into speech: {ans}"
        assert lens["short"] < lens["detailed"], f"Length ordering failed: {lens}"

        # 4. Verify SSE streaming chunks for OpenAvatarChat / Pipecat compatibility
        sse_req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps(
                {
                    "model": "edu-qa-short",
                    "stream": True,
                    "messages": [{"role": "user", "content": "ReAct 框架落地有哪些痛点？"}],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(sse_req, timeout=5) as r:
            sse_text = r.read().decode("utf-8")
        assert "chat.completion.chunk" in sse_text and "data: [DONE]" in sse_text

        # 5. Verify /v1/feedback rubric evaluation
        fb_req = urllib.request.Request(
            f"{base}/v1/feedback",
            data=json.dumps(
                {
                    "item_id": "agent-01",
                    "learner_answer": "ChatBot 是开环文本生成，Agent 是闭环决策系统，能根据工具返回结果动态调整路径。",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(fb_req, timeout=5) as r:
            fb = json.loads(r.read().decode("utf-8"))
        assert fb["score"] >= 0.5 and fb["feedback_text"], f"Unexpected feedback: {fb}"

        # 6. Verify /v1/tts real tiny-zh-tts audio synthesis
        tts_req = urllib.request.Request(
            f"{base}/v1/tts",
            data=json.dumps({"text": "你好，这是大厂面试官实时语音端到端验证。"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(tts_req, timeout=10) as r:
            wav_bytes = r.read()
            tts_backend = r.headers.get("X-TTS-Backend")
            tts_dur = r.headers.get("X-TTS-Duration")
        assert wav_bytes.startswith(b"RIFF") and len(wav_bytes) > 10_000

        # 7. Verify downloaded real-human MP4 videos are served if present
        video_dir = ROOT / "artifacts" / "qa_pack" / "videos"
        mp4s = sorted(video_dir.glob("*.mp4")) if video_dir.is_dir() else []
        served_videos = []
        for mp4 in mp4s:
            with opener.open(f"{base}/videos/{mp4.name}", timeout=5) as r:
                head = r.read(16)
            assert b"ftyp" in head, f"Invalid MP4 header for {mp4.name}"
            served_videos.append(mp4.name)

        print(
            json.dumps(
                {
                    "e2e_status": "PASS",
                    "port": port,
                    "length_chars": lens,
                    "feedback_score": fb["score"],
                    "tts_backend": tts_backend,
                    "tts_duration_sec": tts_dur,
                    "tts_wav_bytes": len(wav_bytes),
                    "served_real_human_mp4s": served_videos,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
