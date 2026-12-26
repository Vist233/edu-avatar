#!/usr/bin/env python3
"""Replace video background with any real photo/video using temporal-consistent RVM matting.

Supports:
  - RobustVideoMatting (RVM, temporal-consistent, zero hair flicker) when torch is available
  - Clean alpha compositing + optional realistic webcam depth-of-field blur (--bg-blur)
  - Subtle foreground/background brightness & color-temperature matching (--match-color)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import numpy as np


def composite_frame(
    fg_rgb: np.ndarray,
    alpha: np.ndarray,
    bg_rgb: np.ndarray,
    match_color: bool = True,
) -> np.ndarray:
    """Alpha-blend foreground RGB onto a real background RGB with optional lighting harmonization."""
    fg = fg_rgb.astype(np.float32)
    bg = bg_rgb.astype(np.float32)
    a = np.clip(alpha.astype(np.float32), 0.0, 1.0)
    if a.ndim == 2:
        a = a[:, :, None]

    if match_color and float(a.mean()) > 0.05:
        # Subtle (20%) color-cast harmonization so the person blends naturally into the new real room
        fg_mask = a[:, :, 0] > 0.5
        if np.any(fg_mask):
            fg_mean = fg[fg_mask].mean(axis=0)
            bg_mean = bg.mean(axis=(0, 1))
            shift = (bg_mean - fg_mean) * 0.15
            fg = np.clip(fg + shift[None, None, :], 0.0, 255.0)

    out = fg * a + bg * (1.0 - a)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _load_real_background(bg_path: Path, width: int, height: int, blur_sigma: float = 0.0) -> np.ndarray:
    import cv2

    img = cv2.imread(str(bg_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to read background image: {bg_path}")
    # Center-crop to match target aspect ratio without stretching
    bh, bw = img.shape[:2]
    target_ratio = width / float(height)
    cur_ratio = bw / float(bh)
    if cur_ratio > target_ratio:
        new_w = int(bh * target_ratio)
        x0 = (bw - new_w) // 2
        img = img[:, x0 : x0 + new_w]
    else:
        new_h = int(bw / target_ratio)
        y0 = (bh - new_h) // 2
        img = img[y0 : y0 + new_h, :]

    img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
    if blur_sigma > 0:
        ksize = int(blur_sigma * 6) | 1
        img = cv2.GaussianBlur(img, (ksize, ksize), blur_sigma)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def replace_video_background_rvm(
    input_video: Path,
    bg_image: Path,
    output_video: Path,
    bg_blur: float = 4.0,
    match_color: bool = True,
    device: str = "cuda",
) -> None:
    """Run RobustVideoMatting (RVM) on input_video and composite onto a real background image."""
    import cv2
    import torch

    use_device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    model = torch.hub.load(
        "PeterL1n/RobustVideoMatting", "mobilenetv3", trust_repo=True
    ).to(use_device).eval()

    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open input video: {input_video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    bg_rgb = _load_real_background(bg_image, width, height, blur_sigma=bg_blur)

    output_video.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{width}x{height}",
        "-pix_fmt",
        "rgb24",
        "-r",
        f"{fps:.3f}",
        "-i",
        "-",
        "-i",
        str(input_video),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "fast",
        "-c:a",
        "copy",
        "-shortest",
        str(output_video),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    rec = [None] * 4
    downsample_ratio = min(512.0 / max(width, height), 1.0)

    with torch.no_grad():
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            src = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().to(use_device) / 255.0
            fgr, pha, *rec = model(src, *rec, downsample_ratio=downsample_ratio)
            fgr_np = (fgr[0].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
            pha_np = pha[0, 0].cpu().numpy()
            out_rgb = composite_frame(fgr_np, pha_np, bg_rgb, match_color=match_color)
            proc.stdin.write(out_rgb.tobytes())

    cap.release()
    proc.stdin.close()
    stderr = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg mux failed ({ret}): {stderr[-400:]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Replace video background with a real photo using RVM")
    parser.add_argument("--input", required=True, type=Path, help="Input lip-synced real-human MP4")
    parser.add_argument("--bg", required=True, type=Path, help="Real background image (JPG/PNG)")
    parser.add_argument("--output", required=True, type=Path, help="Output MP4 path")
    parser.add_argument("--bg-blur", type=float, default=4.0, help="Shallow DOF blur sigma (0 = sharp)")
    parser.add_argument("--no-color-match", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    replace_video_background_rvm(
        input_video=args.input,
        bg_image=args.bg,
        output_video=args.output,
        bg_blur=args.bg_blur,
        match_color=not args.no_color_match,
        device=args.device,
    )
    print(f"Composited real background -> {args.output}")


if __name__ == "__main__":
    main()
