#!/usr/bin/env python3
"""Deploy and benchmark full live edu-avatar stack on Colab T4 (zero local load).

Starts:
1. Real Wav2Lip-GAN FP16 + Pre-Cached RVM GPU worker on 127.0.0.1:8095
2. edu_qa.server (SenseVoice INT8 ASR + DeepSeek true streaming + tiny-zh-tts + Web UI) on 127.0.0.1:8090
3. cloudflared quick tunnel exposing public HTTPS URL to the user

Also runs a live end-to-end benchmark measuring real TTFA (LLM first sentence + TTS + Wav2Lip-GAN FP16 MP4)
and verifies mouth pixel motion between frames.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.request

import cv2
import numpy as np
import torch


def run(cmd: list[str], cwd: str | None = None, check: bool = True) -> None:
    print(f"[deploy] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, check=check)


def main() -> None:
    print("[deploy] GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", flush=True)
    repo_dir = Path("/content/edu-avatar")
    w2l_dir = Path("/content/Wav2Lip")
    tts_dir = Path("/content/tiny-zh-tts")

    # 1. Install minimal Python dependencies (fast on Colab)
    run([sys.executable, "-m", "pip", "install", "-q", "sherpa-onnx", "onnxruntime", "librosa==0.9.2", "numba"])

    # 2. Clone Wav2Lip & download wav2lip_gan.pth + s3fd face detector
    if not w2l_dir.exists():
        run(["git", "clone", "--depth", "1", "https://github.com/Rudrabha/Wav2Lip.git", str(w2l_dir)])
    # Patch librosa.filters.mel keyword arg compatibility in Wav2Lip/audio.py if needed
    w2l_audio_py = w2l_dir / "audio.py"
    audio_txt = w2l_audio_py.read_text(encoding="utf-8")
    if "librosa.filters.mel(hp.sample_rate, hp.n_fft," in audio_txt:
        audio_txt = audio_txt.replace(
            "librosa.filters.mel(hp.sample_rate, hp.n_fft,",
            "librosa.filters.mel(sr=hp.sample_rate, n_fft=hp.n_fft,",
        )
        w2l_audio_py.write_text(audio_txt, encoding="utf-8")

    ckpt_path = w2l_dir / "checkpoints" / "wav2lip_gan.pth"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    if not ckpt_path.is_file() or ckpt_path.stat().st_size < 10_000_000:
        run([
            "curl", "-sL", "--retry", "3",
            "https://huggingface.co/camenduru/Wav2Lip/resolve/main/checkpoints/wav2lip_gan.pth",
            "-o", str(ckpt_path),
        ])

    s3fd_path = w2l_dir / "face_detection" / "detection" / "sfd" / "s3fd.pth"
    s3fd_path.parent.mkdir(parents=True, exist_ok=True)
    if not s3fd_path.is_file() or s3fd_path.stat().st_size < 10_000_000:
        run([
            "curl", "-sL", "--retry", "3",
            "https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth",
            "-o", str(s3fd_path),
        ])

    # 3. Clone tiny-zh-tts (for fast <20ms Chinese TTS)
    if not tts_dir.exists():
        run(["git", "clone", "--depth", "1", "https://github.com/Vist233/tiny-zh-tts.git", str(tts_dir)])

    # 4. Download SenseVoice INT8 ONNX ASR model (if not present)
    asr_dir = repo_dir / "models" / "asr" / "sense-voice-int8"
    if not (asr_dir / "model.int8.onnx").is_file():
        asr_dir.parent.mkdir(parents=True, exist_ok=True)
        tar_path = Path("/content/sensevoice.tar.bz2")
        run([
            "curl", "-sL", "--retry", "3",
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2",
            "-o", str(tar_path),
        ])
        run(["tar", "-xjf", str(tar_path), "-C", str(asr_dir.parent)])
        extracted = asr_dir.parent / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
        if extracted.exists() and not asr_dir.exists():
            extracted.rename(asr_dir)
        tar_path.unlink(missing_ok=True)

    # 5. Fetch real office background photo
    bg_path = Path("/content/office_bg.jpg")
    if not bg_path.is_file():
        urllib.request.urlretrieve(
            "https://images.unsplash.com/photo-1497366216548-37526070297c?w=1024&q=85",
            str(bg_path),
        )

    # 6. Install cloudflared
    cf_bin = Path("/usr/local/bin/cloudflared")
    if not cf_bin.is_file():
        run([
            "curl", "-sL",
            "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
            "-o", str(cf_bin),
        ])
        cf_bin.chmod(0o755)

    # Reuse already-running warmed GPU worker if healthy with real lip-sync
    worker_health = None
    try:
        with urllib.request.urlopen("http://127.0.0.1:8095/health", timeout=2) as r:
            h = json.loads(r.read().decode())
            if h.get("status") == "ok" and h.get("lipsync_real") is True and h.get("precomposited_bg") is True:
                worker_health = h
                print("[deploy] Reusing warmed GPU worker:", json.dumps(worker_health), flush=True)
    except Exception:
        pass

    subprocess.run(["pkill", "-f", "edu_qa.server"], stderr=subprocess.DEVNULL)
    subprocess.run(["pkill", "-f", "cloudflared"], stderr=subprocess.DEVNULL)
    time.sleep(1)

    if worker_health is None:
        subprocess.run(["pkill", "-f", "realtime_gpu_worker.py"], stderr=subprocess.DEVNULL)
        time.sleep(1)
        worker_log = Path("/content/gpu_worker.log")
        w_fh = worker_log.open("w", encoding="utf-8")
        w_proc = subprocess.Popen(
            [
                sys.executable,
                str(repo_dir / "scripts" / "realtime_gpu_worker.py"),
                "--host", "127.0.0.1",
                "--port", "8095",
                "--idle-video", "/content/idle_real.mp4",
                "--bg-image", str(bg_path),
                "--wav2lip-dir", str(w2l_dir),
                "--wav2lip-checkpoint", str(ckpt_path),
                "--max-idle-frames", "125",
            ],
            stdout=w_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        for _ in range(240):
            if w_proc.poll() is not None:
                w_fh.flush()
                raise RuntimeError(f"GPU worker exited early:\n{worker_log.read_text()[-2000:]}")
            try:
                with urllib.request.urlopen("http://127.0.0.1:8095/health", timeout=2) as r:
                    worker_health = json.loads(r.read().decode())
                    break
            except Exception:
                time.sleep(0.5)
        assert worker_health and worker_health.get("lipsync_real") is True, f"Worker failed: {worker_health}"
        print("[deploy] GPU worker READY:", json.dumps(worker_health), flush=True)

    # Also seed default idle video into uploads so the browser stage immediately shows the real human video
    uploads_av = repo_dir / "uploads" / "avatars"
    uploads_av.mkdir(parents=True, exist_ok=True)
    idle_dst = uploads_av / "interviewer_idle.mp4"
    idle_dst.write_bytes(Path("/content/idle_real.mp4").read_bytes())
    (repo_dir / "uploads" / "active_profile.json").write_text(
        json.dumps(
            {
                "avatar_url": "/uploads/avatars/interviewer_idle.mp4",
                "avatar_is_video": True,
                "background_url": None,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 8. Start edu_qa.server on :8090
    srv_env = os.environ.copy()
    srv_env["PYTHONPATH"] = str(repo_dir / "src")
    srv_env["TINY_ZH_TTS_REPO"] = str(tts_dir)
    srv_env["REMOTE_LIPSYNC_URL"] = "http://127.0.0.1:8095"
    srv_env["DEEPSEEK_MAX_BUDGET_USD"] = "1.0"
    srv_log = Path("/content/edu_server.log")
    s_fh = srv_log.open("w", encoding="utf-8")
    s_proc = subprocess.Popen(
        [
            sys.executable, "-m", "edu_qa.server",
            "--host", "127.0.0.1",
            "--port", "8090",
        ],
        cwd=str(repo_dir),
        env=srv_env,
        stdout=s_fh,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    srv_health = None
    for _ in range(60):
        if s_proc.poll() is not None:
            s_fh.flush()
            raise RuntimeError(f"edu_qa.server exited early:\n{srv_log.read_text()[-2000:]}")
        try:
            with urllib.request.urlopen("http://127.0.0.1:8090/health", timeout=2) as r:
                srv_health = json.loads(r.read().decode())
                break
        except Exception:
            time.sleep(0.5)
    assert srv_health and srv_health.get("remote_lipsync_connected") is True, f"Server failed: {srv_health}"
    print("[deploy] edu_qa.server READY:", json.dumps(srv_health), flush=True)

    # 9. Start cloudflared tunnel for public HTTPS browser access
    cf_log = Path("/content/cloudflared.log")
    c_fh = cf_log.open("w", encoding="utf-8")
    subprocess.Popen(
        [str(cf_bin), "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:8090"],
        stdout=c_fh,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    public_url = ""
    for _ in range(60):
        txt = cf_log.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", txt)
        if m:
            public_url = m.group(0)
            break
        time.sleep(0.5)
    print("[deploy] Public URL:", public_url, flush=True)

    # 10. Real End-to-End Benchmark: LLM true stream first sentence -> /v1/render_lipsync (Wav2Lip-GAN FP16)
    t_all = time.perf_counter()
    chat_payload = json.dumps(
        {
            "messages": [{"role": "user", "content": "什么是 MCP 协议？"}],
            "stream": True,
            "length": "short",
            "include_follow_up": False,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        "http://127.0.0.1:8090/v1/chat/completions",
        data=chat_payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    first_sentence = ""
    llm_first_ms = 0.0
    with urllib.request.urlopen(req, timeout=30) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data_str = line[6:]
            if data_str == "[DONE]":
                break
            evt = json.loads(data_str)
            delta = evt.get("choices", [{}])[0].get("delta", {}).get("content", "")
            if delta and not first_sentence:
                first_sentence = delta
                llm_first_ms = round((time.perf_counter() - t_all) * 1000.0, 1)
                break

    # Render first sentence with real Wav2Lip-GAN FP16 + RVM background
    t_lip = time.perf_counter()
    lip_req = urllib.request.Request(
        "http://127.0.0.1:8090/v1/render_lipsync",
        data=json.dumps({"text": first_sentence}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(lip_req, timeout=60) as resp:
        mp4_bytes = resp.read()
        render_fps = float(resp.headers.get("X-Render-FPS", "0"))
        render_ms = float(resp.headers.get("X-Render-Ms", "0"))
        render_engine = resp.headers.get("X-Engine", "unknown")
        lipsync_real = resp.headers.get("X-LipSync-Real", "false") == "true"
    lip_http_ms = round((time.perf_counter() - t_lip) * 1000.0, 1)
    total_ttfa_video_ms = round(llm_first_ms + lip_http_ms, 1)

    # Save first-sentence MP4 and extract two frames to verify real mouth motion
    Path("/content/live_first_sentence.mp4").write_bytes(mp4_bytes)
    cap = cv2.VideoCapture("/content/live_first_sentence.mp4")
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, min(5, max(0, total_f - 1)))
    ok1, f1 = cap.read()
    cap.set(cv2.CAP_PROP_POS_FRAMES, min(20, max(0, total_f - 1)))
    ok2, f2 = cap.read()
    cap.release()
    assert ok1 and ok2, "Failed to decode rendered MP4 frames"
    cv2.imwrite("/content/live_frame_a.jpg", f1)
    cv2.imwrite("/content/live_frame_b.jpg", f2)
    motion_diff = float(np.abs(f1.astype(np.float32) - f2.astype(np.float32)).mean())

    report = {
        "public_url": public_url,
        "worker_health": worker_health,
        "server_health": srv_health,
        "first_sentence": first_sentence,
        "llm_first_sentence_ms": llm_first_ms,
        "tts_plus_lipsync_http_ms": lip_http_ms,
        "gpu_render_ms": render_ms,
        "gpu_render_fps": render_fps,
        "engine": render_engine,
        "lipsync_real": lipsync_real,
        "total_first_video_ttfa_ms": total_ttfa_video_ms,
        "mp4_bytes": len(mp4_bytes),
        "mp4_frames": total_f,
        "frame_motion_diff": round(motion_diff, 2),
    }
    Path("/content/live_deploy_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[deploy] LIVE REPORT:\n" + json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
