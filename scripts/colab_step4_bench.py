import json
from pathlib import Path
import subprocess
import time
import urllib.request

import cv2
import numpy as np
import torch

print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
urllib.request.urlretrieve(
    "https://images.unsplash.com/photo-1497366216548-37526070297c?w=1024&q=85",
    "/content/office_bg.jpg",
)

log_path = Path("/content/worker.log")
log_fh = log_path.open("w", encoding="utf-8")
proc = subprocess.Popen(
    [
        "python3",
        "/content/realtime_gpu_worker.py",
        "--host",
        "127.0.0.1",
        "--port",
        "8095",
        "--idle-video",
        "/content/idle_real.mp4",
        "--bg-image",
        "/content/office_bg.jpg",
    ],
    stdout=log_fh,
    stderr=subprocess.STDOUT,
)
try:
    health = None
    for _ in range(120):
        if proc.poll() is not None:
            log_fh.flush()
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1000:]
            raise RuntimeError(f"Worker exited early (rc={proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen("http://127.0.0.1:8095/health", timeout=2) as r:
                health = json.loads(r.read().decode())
                break
        except Exception:
            time.sleep(0.5)
    if not health or health.get("status") != "ok":
        log_fh.flush()
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-1000:]
        raise RuntimeError(f"Worker health check timed out:\n{tail}")

    wav = Path("/content/sentence1.wav").read_bytes()
    runs = []
    mp4_last = b""
    engine = "unknown"
    lipsync_real = False
    for i in range(3):
        t0 = time.perf_counter()
        req = urllib.request.Request(
            "http://127.0.0.1:8095/render_chunk",
            data=wav,
            headers={"Content-Type": "audio/wav"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            mp4_last = r.read()
            fps = float(r.headers.get("X-Render-FPS", "0"))
            srv_ms = float(r.headers.get("X-Render-Ms", "0"))
            engine = r.headers.get("X-Engine", "unknown")
            lipsync_real = r.headers.get("X-LipSync-Real", "false").lower() == "true"
        http_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        runs.append(
            {
                "run": i + 1,
                "http_ms": http_ms,
                "server_ms": srv_ms,
                "fps": fps,
                "mp4_bytes": len(mp4_last),
                "engine": engine,
                "lipsync_real": lipsync_real,
            }
        )

    Path("/content/step4_chunk.mp4").write_bytes(mp4_last)
    cap = cv2.VideoCapture("/content/step4_chunk.mp4")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 25)
    ok, frame_before = cap.read()
    cap.release()
    assert ok, "Failed to read frame 25"
    cv2.imwrite("/content/step4_frame.jpg", frame_before)

    # Swap to a distinct blue-tinted studio background and verify rendered pixels actually change
    alt_bg = np.full((512, 512, 3), (180, 90, 30), dtype=np.uint8)
    ok_enc, alt_buf = cv2.imencode(".jpg", alt_bg)
    assert ok_enc
    t_bg = time.perf_counter()
    bg_req = urllib.request.Request(
        "http://127.0.0.1:8095/set_background",
        data=alt_buf.tobytes(),
        headers={"Content-Type": "image/jpeg"},
        method="POST",
    )
    with urllib.request.urlopen(bg_req, timeout=10) as r:
        bg_ok = json.loads(r.read().decode())["ok"]
    bg_swap_ms = round((time.perf_counter() - t_bg) * 1000.0, 1)

    verify_req = urllib.request.Request(
        "http://127.0.0.1:8095/render_chunk",
        data=wav,
        headers={"Content-Type": "audio/wav"},
        method="POST",
    )
    with urllib.request.urlopen(verify_req, timeout=30) as r:
        Path("/content/step4_chunk_swapped.mp4").write_bytes(r.read())
    cap2 = cv2.VideoCapture("/content/step4_chunk_swapped.mp4")
    cap2.set(cv2.CAP_PROP_POS_FRAMES, 25)
    ok2, frame_after = cap2.read()
    cap2.release()
    assert ok2, "Failed to read post-swap frame 25"
    bg_pixel_diff = float(np.abs(frame_before.astype(np.float32) - frame_after.astype(np.float32)).mean())

    report = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "engine": engine,
        "lipsync_real": lipsync_real,
        "health": health,
        "chunk_runs": runs,
        "avg_chunk_http_ms": round(sum(x["http_ms"] for x in runs) / len(runs), 1),
        "avg_render_fps": round(sum(x["fps"] for x in runs) / len(runs), 1),
        "bg_swap_ms": bg_swap_ms,
        "bg_swap_pixel_diff": round(bg_pixel_diff, 2),
        "bg_swap_ok": bool(bg_ok and bg_pixel_diff > 5.0),
        "sla_chunk_le_2000ms": all(x["http_ms"] <= 2000.0 for x in runs),
        "sla_fps_ge_25": all(x["fps"] >= 25.0 for x in runs),
    }
    Path("/content/step4_gpu_bench.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
finally:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    log_fh.close()
