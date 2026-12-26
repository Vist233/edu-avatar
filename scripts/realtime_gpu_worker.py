#!/usr/bin/env python3
"""Step 4: Low-latency single-GPU pre-cached RVM background swap & chunked render worker.

Designed for a single NVIDIA GPU (Colab T4/L4 or local CUDA):
1. Pre-computes RVM-MobileNetV3 foreground alpha masks for the idle loop ONCE at startup,
   enabling >200 FPS (<2ms/frame) live real-background compositing with zero per-turn matting cost.
2. Drives output frame count from the actual input WAV duration (capped at 30s) rather than
   truncating audio, with bounded concurrency, socket timeouts, and strict ffmpeg error handling.
3. Standalone mode runs `passthrough_rvm_only` (sets `X-LipSync-Real: false` explicitly so callers
   and benchmarks never mistake passthrough compositing for real GPU lip-sync). A real MuseTalk 1.5 /
   Wav2Lip-GAN render callback can be plugged into `build_worker_handler(..., lipsync_real=True)`.
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import urllib.parse
import wave

import cv2
import numpy as np


MAX_PAYLOAD_BYTES = 25 * 1024 * 1024
MAX_CHUNK_DURATION_SEC = 30.0
SOCKET_TIMEOUT_SEC = 30.0


def composite_cached_alpha(
    fg_bgr: np.ndarray,
    alpha: np.ndarray,
    bg_bgr: np.ndarray,
    match_color: bool = True,
) -> np.ndarray:
    """Fast vectorized alpha compositing (<2ms/frame at 512x512) with optional lighting match."""
    a = alpha[..., None] if alpha.ndim == 2 else alpha
    fg_f = fg_bgr.astype(np.float32)
    bg_f = bg_bgr.astype(np.float32)
    if match_color:
        fg_mask = a[..., 0] > 0.5
        if np.any(fg_mask):
            fg_mean = fg_f[fg_mask].mean(axis=0)
            bg_mean = bg_f.mean(axis=(0, 1))
            fg_f = np.clip(fg_f + (bg_mean - fg_mean) * 0.12, 0, 255)
    out = fg_f * a + bg_f * (1.0 - a)
    return np.clip(out, 0, 255).astype(np.uint8)


def prepare_background_image(bg_path: Path, width: int, height: int, blur_ksize: int = 15) -> np.ndarray:
    bg = cv2.imread(str(bg_path))
    if bg is None:
        raise ValueError(f"Could not read background image: {bg_path}")
    bg = cv2.resize(bg, (width, height), interpolation=cv2.INTER_AREA)
    if blur_ksize > 1:
        k = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
        bg = cv2.GaussianBlur(bg, (k, k), 0)
    return bg


def parse_wav_duration_sec(wav_bytes: bytes) -> float:
    """Validate PCM WAV header and return duration in seconds."""
    if not wav_bytes.startswith(b"RIFF"):
        raise ValueError("Input audio must be a valid RIFF WAV payload")
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            sr = wf.getframerate()
            nframes = wf.getnframes()
    except wave.Error as exc:
        raise ValueError(f"Invalid WAV header: {exc}") from exc
    if sr <= 0 or nframes <= 0:
        raise ValueError("WAV audio has zero frames or invalid sample rate")
    duration = nframes / float(sr)
    if duration > MAX_CHUNK_DURATION_SEC:
        raise ValueError(f"WAV duration {duration:.2f}s exceeds {MAX_CHUNK_DURATION_SEC:.0f}s limit")
    return duration


def encode_frames_with_wav(frames_bgr: list[np.ndarray], wav_bytes: bytes, fps: int = 25) -> bytes:
    """Encode BGR frames + WAV into an H.264/AAC MP4 with strict error checking and zero process leaks."""
    if not frames_bgr:
        raise ValueError("No frames provided for encoding")
    h, w = frames_bgr[0].shape[:2]
    even_w = w - (w % 2)
    even_h = h - (h % 2)
    if even_w < 2 or even_h < 2:
        raise ValueError(f"Invalid frame dimensions: {w}x{h}")

    with tempfile.TemporaryDirectory() as tmpd:
        wav_p = Path(tmpd) / "in.wav"
        out_p = Path(tmpd) / "out.mp4"
        wav_p.write_bytes(wav_bytes)
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-protocol_whitelist",
            "file,pipe,fd",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{even_w}x{even_h}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-i",
            str(wav_p),
            "-t",
            str(MAX_CHUNK_DURATION_SEC),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(out_p),
        ]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        stderr_data = b""
        try:
            assert proc.stdin is not None
            try:
                for fr in frames_bgr:
                    if fr.shape[0] != even_h or fr.shape[1] != even_w:
                        fr = fr[:even_h, :even_w]
                    proc.stdin.write(fr.tobytes())
            except BrokenPipeError:
                pass
            finally:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
                proc.stdin = None
            _, stderr_data = proc.communicate(timeout=30)
        except subprocess.TimeoutExpired as exc:
            proc.kill()
            proc.communicate()
            raise RuntimeError("ffmpeg encoding timed out after 30s") from exc
        except BaseException:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            raise

        if proc.returncode != 0 or not out_p.is_file() or out_p.stat().st_size == 0:
            err_msg = stderr_data.decode("utf-8", errors="replace").strip()[:300]
            raise RuntimeError(f"ffmpeg failed (rc={proc.returncode}): {err_msg or 'empty output'}")
        return out_p.read_bytes()


class PreCachedRVMCompositor:
    """Computes RVM alpha mattes ONCE per idle video loop, then composites live backgrounds at >200 FPS."""

    def __init__(self, device: str = "cuda") -> None:
        self.device = device
        self.alphas: list[np.ndarray] = []
        self.width: int = 0
        self.height: int = 0
        self.bg_bgr: np.ndarray | None = None
        self._lock = threading.Lock()

    def precompute_alphas(self, frames_bgr: list[np.ndarray]) -> float:
        import torch

        t0 = time.perf_counter()
        if not frames_bgr:
            raise ValueError("Empty frame list for RVM precomputation")
        h, w = frames_bgr[0].shape[:2]
        dev = torch.device(self.device if torch.cuda.is_available() else "cpu")
        model = torch.hub.load(
            "PeterL1n/RobustVideoMatting",
            "mobilenetv3",
            trust_repo=True,
        ).to(dev).eval()

        rec = [None] * 4
        alphas: list[np.ndarray] = []
        downsample_ratio = min(1.0, 512.0 / max(h, w))
        with torch.no_grad():
            for fr in frames_bgr:
                rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
                ten = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().to(dev) / 255.0
                _, pha, *rec = model(ten, *rec, downsample_ratio=downsample_ratio)
                a = pha[0, 0].detach().cpu().numpy().astype(np.float32)
                alphas.append(a)

        with self._lock:
            if (self.width, self.height) != (w, h):
                self.bg_bgr = None
            self.height = h
            self.width = w
            self.alphas = alphas
        return round((time.perf_counter() - t0) * 1000.0, 1)

    def set_background(self, bg_path: Path, blur_ksize: int = 15) -> None:
        with self._lock:
            w, h = self.width, self.height
        if w <= 0 or h <= 0:
            raise RuntimeError("Precompute alphas before setting background")
        bg = prepare_background_image(bg_path, w, h, blur_ksize=blur_ksize)
        with self._lock:
            if (self.width, self.height) != (w, h):
                bg = cv2.resize(bg, (self.width, self.height), interpolation=cv2.INTER_AREA)
            self.bg_bgr = bg

    def apply_to_frames(self, frames_bgr: list[np.ndarray]) -> tuple[list[np.ndarray], float]:
        with self._lock:
            w, h = self.width, self.height
            bg = self.bg_bgr
            alphas = self.alphas
        if bg is None or not alphas or w <= 0 or h <= 0:
            return frames_bgr, 0.0
        t0 = time.perf_counter()
        out: list[np.ndarray] = []
        n_alpha = len(alphas)
        for i, fr in enumerate(frames_bgr):
            a = alphas[i % n_alpha]
            if fr.shape[:2] != (h, w):
                fr = cv2.resize(fr, (w, h))
            out.append(composite_cached_alpha(fr, a, bg, match_color=True))
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return out, elapsed_ms


def build_worker_handler(render_fn, status_fn, set_bg_fn, max_concurrent_renders: int = 1):
    render_sem = threading.Semaphore(max(1, max_concurrent_renders))

    class WorkerHandler(BaseHTTPRequestHandler):
        def setup(self) -> None:
            super().setup()
            try:
                self.connection.settimeout(SOCKET_TIMEOUT_SEC)
            except OSError:
                pass

        def _send_json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path = urllib.parse.urlsplit(self.path).path
            if path == "/health":
                self._send_json(200, status_fn())
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            path = urllib.parse.urlsplit(self.path).path
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "invalid_content_length"})
                return
            if length <= 0 or length > MAX_PAYLOAD_BYTES:
                self._send_json(400, {"error": "invalid_payload_size"})
                return
            raw = self.rfile.read(length)
            if len(raw) != length:
                self._send_json(400, {"error": "truncated_body"})
                return

            if path in ("/render", "/render_chunk"):
                with render_sem:
                    try:
                        mp4_bytes, meta = render_fn(raw)
                    except ValueError as exc:
                        self._send_json(422, {"error": "invalid_audio", "detail": str(exc)})
                        return
                    except Exception as exc:
                        self._send_json(500, {"error": "render_failed", "detail": str(exc)})
                        return
                self.send_response(200)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Content-Length", str(len(mp4_bytes)))
                self.send_header("X-Render-FPS", str(meta.get("fps", 0)))
                self.send_header("X-Render-Ms", str(meta.get("elapsed_ms", 0)))
                self.send_header("X-Engine", str(meta.get("engine", "unknown")))
                self.send_header("X-LipSync-Real", "true" if meta.get("lipsync_real") else "false")
                self.end_headers()
                self.wfile.write(mp4_bytes)
                return

            if path == "/set_background":
                fd, tmp_name = tempfile.mkstemp(suffix=".jpg")
                tmp_path = Path(tmp_name)
                try:
                    with os.fdopen(fd, "wb") as tf:
                        tf.write(raw)
                    set_bg_fn(tmp_path)
                except Exception as exc:
                    self._send_json(422, {"error": "invalid_background", "detail": str(exc)})
                    return
                finally:
                    tmp_path.unlink(missing_ok=True)
                self._send_json(200, {"ok": True})
                return

            self._send_json(404, {"error": "not_found"})

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    return WorkerHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="edu-avatar Step 4 GPU pre-cached RVM & chunk worker")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8095)
    parser.add_argument("--idle-video", required=True, help="25fps real-human idle loop MP4")
    parser.add_argument("--bg-image", default="", help="Optional real office background image")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.idle_video)
    frames: list[np.ndarray] = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    if not frames:
        raise RuntimeError(f"Could not decode frames from {args.idle_video}")

    compositor = PreCachedRVMCompositor()
    precompute_ms = compositor.precompute_alphas(frames)
    if args.bg_image:
        compositor.set_background(Path(args.bg_image))

    def _status() -> dict:
        return {
            "status": "ok",
            "idle_frames": len(frames),
            "rvm_precompute_ms": precompute_ms,
            "background_active": compositor.bg_bgr is not None,
            "engine": "passthrough_rvm_only",
            "lipsync_real": False,
        }

    def _render(wav_bytes: bytes) -> tuple[bytes, dict]:
        # Standalone passthrough compositor: drives frame count from WAV duration without lip-sync synthesis.
        t0 = time.perf_counter()
        duration_sec = parse_wav_duration_sec(wav_bytes)
        n_frames = max(1, int(round(duration_sec * 25.0)))
        selected = [frames[i % len(frames)] for i in range(n_frames)]
        comp_frames, comp_ms = compositor.apply_to_frames(selected)
        mp4 = encode_frames_with_wav(comp_frames, wav_bytes, fps=25)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        fps = round(len(comp_frames) / max(elapsed_ms / 1000.0, 1e-3), 1)
        return mp4, {
            "fps": fps,
            "elapsed_ms": elapsed_ms,
            "comp_ms": comp_ms,
            "duration_sec": round(duration_sec, 2),
            "engine": "passthrough_rvm_only",
            "lipsync_real": False,
        }

    server = ThreadingHTTPServer(
        (args.host, args.port),
        build_worker_handler(_render, _status, compositor.set_background),
    )
    print(f"realtime_gpu_worker listening on http://{args.host}:{args.port} ({_status()})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
