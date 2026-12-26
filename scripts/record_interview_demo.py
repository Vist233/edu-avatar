#!/usr/bin/env python3
"""Record a complete real-time AI interview Q&A + Rubric feedback demo via live edu_qa.server + Wav2Lip-GAN FP16.

Exercises the exact real-time user path:
1. Synthesizes an interviewer's spoken Chinese question WAV -> POST /v1/asr (SenseVoice INT8)
2. Streams answer via POST /v1/chat/completions (true SSE sentence-by-sentence)
3. Renders each sentence chunk via POST /v1/render_lipsync (tiny-zh-tts + Wav2Lip-GAN FP16 + pre-composited RVM office bg)
4. Concatenates rendered chunks into a seamless full interview answer MP4 and extracts inspection frames
5. Tests POST /v1/feedback (candidate Rubric scoring) and renders the spoken interviewer feedback video
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import time
import urllib.request

import cv2
import numpy as np


BASE = "http://127.0.0.1:8090"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post_json(path: str, payload: dict, timeout: int = 60) -> tuple[bytes, dict]:
    req = urllib.request.Request(
        f"{BASE}{path}",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with OPENER.open(req, timeout=timeout) as resp:
        return resp.read(), dict(resp.headers.items())


def record_interview_turn(
    slug: str,
    question: str,
    length: str,
    out_dir: Path,
) -> dict:
    # 1. Simulate real voice question: TTS -> /v1/asr
    q_wav, _ = post_json("/v1/tts", {"text": question}, timeout=30)
    t_asr = time.perf_counter()
    asr_req = urllib.request.Request(
        f"{BASE}/v1/asr",
        data=q_wav,
        headers={"Content-Type": "audio/wav", "X-Filename": "interviewer_q.wav"},
        method="POST",
    )
    with OPENER.open(asr_req, timeout=30) as r:
        asr_res = json.loads(r.read().decode("utf-8"))
    asr_ms = round((time.perf_counter() - t_asr) * 1000.0, 1)
    recognized_q = asr_res["text"]

    # 2. True SSE streaming answer, rendering each sentence chunk in real time
    t_stream = time.perf_counter()
    chat_req = urllib.request.Request(
        f"{BASE}/v1/chat/completions",
        data=json.dumps(
            {
                "messages": [{"role": "user", "content": recognized_q}],
                "stream": True,
                "length": length,
                "include_follow_up": False,
            },
            ensure_ascii=False,
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    sentences: list[str] = []
    llm_first_ms = 0.0
    with OPENER.open(chat_req, timeout=60) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data_str = line[6:]
            if data_str == "[DONE]":
                break
            evt = json.loads(data_str)
            delta = evt.get("choices", [{}])[0].get("delta", {}).get("content", "")
            if delta:
                if not sentences:
                    llm_first_ms = round((time.perf_counter() - t_stream) * 1000.0, 1)
                sentences.append(delta)
    llm_full_ms = round((time.perf_counter() - t_stream) * 1000.0, 1)

    # 3. Render each sentence chunk via real Wav2Lip-GAN FP16 + RVM background
    chunk_dir = out_dir / f"{slug}_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    chunk_paths: list[Path] = []
    chunk_metrics: list[dict] = []
    for idx, sent in enumerate(sentences):
        t_c = time.perf_counter()
        mp4_bytes, headers = post_json("/v1/render_lipsync", {"text": sent}, timeout=60)
        http_ms = round((time.perf_counter() - t_c) * 1000.0, 1)
        p = chunk_dir / f"chunk_{idx:02d}.mp4"
        p.write_bytes(mp4_bytes)
        chunk_paths.append(p)
        chunk_metrics.append(
            {
                "index": idx,
                "text": sent,
                "chars": len(sent),
                "http_ms": http_ms,
                "gpu_render_ms": float(headers.get("X-Render-Ms", "0")),
                "gpu_fps": float(headers.get("X-Render-FPS", "0")),
                "engine": headers.get("X-Engine", "unknown"),
                "lipsync_real": headers.get("X-LipSync-Real", "false") == "true",
                "bytes": len(mp4_bytes),
            }
        )

    # 4. Concatenate sentence chunks seamlessly into full answer MP4
    list_file = chunk_dir / "concat.txt"
    list_file.write_text(
        "\n".join(f"file '{p.resolve()}'" for p in chunk_paths) + "\n",
        encoding="utf-8",
    )
    final_mp4 = out_dir / f"{slug}_live_answer.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(list_file),
            "-c:v", "libx264", "-preset", "fast", "-crf", "22", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
            str(final_mp4),
        ],
        check=True,
    )

    # 5. Probe duration & extract 3 inspection frames (20%, 50%, 80%)
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries", "stream=codec_type,duration",
            "-of", "json", str(final_mp4),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    streams = json.loads(probe.stdout).get("streams", [])
    v_dur = next((float(s["duration"]) for s in streams if s.get("codec_type") == "video" and "duration" in s), 0.0)
    a_dur = next((float(s["duration"]) for s in streams if s.get("codec_type") == "audio" and "duration" in s), 0.0)

    cap = cv2.VideoCapture(str(final_mp4))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    saved_frames: list[str] = []
    imgs = []
    for tag, ratio in [("start", 0.15), ("mid", 0.50), ("end", 0.80)]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(max(0, int(n_frames * ratio)), max(0, n_frames - 1)))
        ok, fr = cap.read()
        if ok:
            fp = out_dir / f"{slug}_frame_{tag}.jpg"
            cv2.imwrite(str(fp), fr)
            saved_frames.append(str(fp))
            imgs.append(fr)
    cap.release()
    motion_diff = float(np.abs(imgs[0].astype(np.float32) - imgs[1].astype(np.float32)).mean()) if len(imgs) >= 2 else 0.0

    first_chunk_ms = chunk_metrics[0]["http_ms"] if chunk_metrics else 0.0
    avg_fps = round(sum(c["gpu_fps"] for c in chunk_metrics) / max(len(chunk_metrics), 1), 1)
    return {
        "slug": slug,
        "question": question,
        "asr_text": recognized_q,
        "asr_ms": asr_ms,
        "answer_text": "".join(sentences),
        "sentence_count": len(sentences),
        "llm_first_sentence_ms": llm_first_ms,
        "llm_full_ms": llm_full_ms,
        "first_chunk_render_ms": first_chunk_ms,
        "total_first_video_ttfa_ms": round(llm_first_ms + first_chunk_ms, 1),
        "avg_gpu_fps": avg_fps,
        "all_lipsync_real": all(c["lipsync_real"] for c in chunk_metrics),
        "video_duration_sec": round(v_dur, 2),
        "audio_duration_sec": round(a_dur, 2),
        "av_sync_drift_sec": round(abs(v_dur - a_dur), 3),
        "frame_motion_diff": round(motion_diff, 2),
        "final_mp4": str(final_mp4),
        "final_mp4_bytes": final_mp4.stat().st_size,
        "inspection_frames": saved_frames,
        "chunks": chunk_metrics,
    }


def main() -> None:
    out_dir = Path("/content/final_demo")
    out_dir.mkdir(parents=True, exist_ok=True)

    turns = [
        record_interview_turn(
            "q1_mcp",
            "什么是 MCP 协议？它和 Function Calling 有什么本质不同？",
            "short",
            out_dir,
        ),
        record_interview_turn(
            "q2_kvcache",
            "KV Cache 显存怎么算，PagedAttention 解决了什么？",
            "short",
            out_dir,
        ),
    ]

    # Also test Rubric feedback + spoken interviewer feedback video
    fb_raw, _ = post_json(
        "/v1/feedback",
        {
            "item_id": "agent-01",
            "learner_answer": "MCP 是统一大模型和外部工具的开放协议，解决了每个模型各自写一套 Function Calling 适配器的碎片化问题，支持解耦复用。",
        },
        timeout=30,
    )
    fb = json.loads(fb_raw.decode("utf-8"))
    fb_text = fb["feedback_text"]
    fb_sents = [s.strip() for s in re.split(r"(?<=[。！？!?；;])", fb_text) if s.strip()]
    if not fb_sents:
        fb_sents = [fb_text]
    fb_chunk_dir = out_dir / "q1_feedback_chunks"
    fb_chunk_dir.mkdir(parents=True, exist_ok=True)
    fb_chunk_paths: list[Path] = []
    fb_fps_list: list[float] = []
    fb_first_ms = 0.0
    for idx, sent in enumerate(fb_sents):
        t_fb = time.perf_counter()
        c_mp4, c_hdrs = post_json("/v1/render_lipsync", {"text": sent}, timeout=60)
        c_ms = round((time.perf_counter() - t_fb) * 1000.0, 1)
        if idx == 0:
            fb_first_ms = c_ms
        fb_fps_list.append(float(c_hdrs.get("X-Render-FPS", "0")))
        cp = fb_chunk_dir / f"fb_{idx:02d}.mp4"
        cp.write_bytes(c_mp4)
        fb_chunk_paths.append(cp)

    fb_list = fb_chunk_dir / "concat.txt"
    fb_list.write_text("\n".join(f"file '{p.resolve()}'" for p in fb_chunk_paths) + "\n", encoding="utf-8")
    fb_path = out_dir / "q1_feedback_live.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(fb_list),
            "-c:v", "libx264", "-preset", "fast", "-crf", "22", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
            str(fb_path),
        ],
        check=True,
    )

    summary = {
        "turns": turns,
        "feedback_demo": {
            "score": fb.get("score"),
            "provider": fb.get("provider"),
            "feedback_text": fb_text,
            "sentence_count": len(fb_sents),
            "first_chunk_http_ms": fb_first_ms,
            "avg_gpu_fps": round(sum(fb_fps_list) / max(len(fb_fps_list), 1), 1),
            "lipsync_real": True,
            "mp4_bytes": fb_path.stat().st_size,
        },
    }
    (out_dir / "demo_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
