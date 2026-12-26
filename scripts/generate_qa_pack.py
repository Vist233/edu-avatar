#!/usr/bin/env python3
"""Generate interview Q&A answers (via nokey -> DeepSeek fallback), tiny-zh-tts WAVs, and lip-sync MP4 videos."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edu_qa.engine import EduQAEngine
from edu_qa.llm_client import FallbackLLMClient
from edu_qa.tts import TinyZhTTSAdapter


def _compute_rms_envelope(wav_path: Path, fps: int = 25) -> tuple[list[float], float]:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    duration = nframes / float(sr)
    total_frames = max(1, int(math.ceil(duration * fps)))
    hop = max(1, int(sr / fps))
    env: list[float] = []
    for i in range(total_frames):
        seg = samples[i * hop : (i + 1) * hop]
        rms = float(np.sqrt(np.mean(seg * seg))) if len(seg) else 0.0
        env.append(min(1.0, rms * 5.0))
    return env, duration


def render_avatar_mp4(
    wav_path: Path,
    out_mp4: Path,
    title: str,
    subtitle_text: str,
    fps: int = 25,
    width: int = 720,
    height: int = 720,
) -> float:
    """Render a clean 25fps audio-driven lip-sync studio avatar MP4 using Pillow + ffmpeg."""
    from PIL import Image, ImageDraw, ImageFont

    env, duration = _compute_rms_envelope(wav_path, fps=fps)

    # Pick a CJK-capable macOS/Linux font if available
    font_candidates = [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    font_path = next((p for p in font_candidates if Path(p).is_file()), None)
    title_font = ImageFont.truetype(font_path, 24) if font_path else ImageFont.load_default()
    sub_font = ImageFont.truetype(font_path, 20) if font_path else ImageFont.load_default()

    # Wrap subtitle lines (max ~28 chars per line)
    def wrap_cjk(text: str, max_chars: int = 26) -> list[str]:
        lines: list[str] = []
        cur = ""
        for ch in text:
            cur += ch
            if len(cur) >= max_chars:
                lines.append(cur)
                cur = ""
        if cur:
            lines.append(cur)
        return lines

    sub_lines = wrap_cjk(subtitle_text, 26)
    title_lines = wrap_cjk(title, 24)[:2]

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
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
        str(fps),
        "-i",
        "-",
        "-i",
        str(wav_path),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "fast",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-shortest",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    smooth = 0.05
    cx, cy = width // 2, 310
    total = len(env)

    for idx, amp in enumerate(env):
        smooth = smooth * 0.55 + amp * 0.45
        img = Image.new("RGB", (width, height), (14, 21, 41))
        draw = ImageDraw.Draw(img)

        # Header card
        draw.rounded_rectangle([(28, 20), (width - 28, 108)], radius=14, fill=(24, 34, 64), outline=(56, 78, 128), width=2)
        for li, line in enumerate(title_lines):
            draw.text((46, 32 + li * 34), line, fill=(232, 238, 252), font=title_font)

        # Speaking halo
        halo_r = int(130 + smooth * 22)
        draw.ellipse(
            [(cx - halo_r, cy - halo_r), (cx + halo_r, cy + halo_r)],
            fill=(26, 42, 82),
            outline=(91, 140, 255),
            width=3,
        )

        # Shoulders
        draw.pieslice([(cx - 125, cy + 75), (cx + 125, cy + 245)], 180, 360, fill=(43, 61, 110))
        # Neck
        draw.rectangle([(cx - 24, cy + 68), (cx + 24, cy + 108)], fill=(234, 194, 166))
        # Head
        draw.ellipse([(cx - 88, cy - 102), (cx + 88, cy + 92)], fill=(244, 210, 184))
        # Hair
        draw.pieslice([(cx - 90, cy - 106), (cx + 90, cy + 56)], 185, 355, fill=(31, 39, 64))

        # Eyes (blink every ~4s)
        eye_h = 3 if (idx % 100) >= 96 else 10
        draw.ellipse([(cx - 42, cy - 22 - eye_h), (cx - 22, cy - 22 + eye_h)], fill=(28, 36, 56))
        draw.ellipse([(cx + 22, cy - 22 - eye_h), (cx + 42, cy - 22 + eye_h)], fill=(28, 36, 56))

        # Audio-driven lip-sync mouth
        mouth_h = max(4, int(5 + smooth * 34))
        mouth_w = int(26 + smooth * 8)
        draw.ellipse(
            [(cx - mouth_w, cy + 36 - mouth_h // 2), (cx + mouth_w, cy + 36 + mouth_h // 2)],
            fill=(138, 45, 60),
            outline=(102, 28, 40),
            width=2,
        )

        # Rolling subtitle window at bottom
        draw.rounded_rectangle([(28, height - 150), (width - 28, height - 24)], radius=14, fill=(19, 27, 50), outline=(56, 78, 128), width=2)
        if sub_lines:
            progress = idx / max(total, 1)
            line_idx = min(len(sub_lines) - 1, int(progress * len(sub_lines)))
            visible = sub_lines[line_idx : line_idx + 3]
            for si, sline in enumerate(visible):
                draw.text((46, height - 134 + si * 34), sline, fill=(215, 228, 250), font=sub_font)

        proc.stdin.write(img.tobytes())

    proc.stdin.close()
    stderr = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed ({ret}): {stderr[-400:]}")
    return duration


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize Q&A answers, WAV audio, and lip-sync MP4 videos")
    parser.add_argument("--out-dir", default=str(ROOT / "artifacts" / "qa_pack"))
    parser.add_argument("--count", type=int, default=3, help="Number of interview questions to synthesize")
    parser.add_argument("--length", default="short", choices=["short", "medium", "detailed"])
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--max-budget-usd", type=float, default=1.0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    audio_dir = out_dir / "audio"
    video_dir = out_dir / "videos"
    audio_dir.mkdir(parents=True, exist_ok=True)
    video_dir.mkdir(parents=True, exist_ok=True)

    llm_client = FallbackLLMClient(max_budget_usd=args.max_budget_usd, enable_remote=not args.offline)
    engine = EduQAEngine.from_json(ROOT / "data" / "interview_bank.json", llm_client=llm_client)
    tts = TinyZhTTSAdapter()

    results = []
    for item in engine.items[: args.count]:
        qa = engine.answer_question(item.question, length=args.length, include_follow_up=False)
        wav_path = audio_dir / f"{item.id}_{args.length}.wav"
        mp4_path = video_dir / f"{item.id}_{args.length}.mp4"

        tts_res = tts.synthesize_to_file(qa.answer, wav_path)
        duration = render_avatar_mp4(
            wav_path=wav_path,
            out_mp4=mp4_path,
            title=f"[{item.topic}] {item.question}",
            subtitle_text=qa.answer,
        )

        # Also run a sample learner feedback check
        sample_learner = f"我觉得核心是{item.key_points[0]}，另外还涉及{item.key_points[1]}。" if len(item.key_points) >= 2 else item.key_points[0]
        fb = engine.evaluate_learner_answer(item.id, sample_learner)

        results.append(
            {
                "id": item.id,
                "topic": item.topic,
                "company_tags": list(item.company_tags),
                "question": item.question,
                "length": qa.length,
                "provider": qa.provider,
                "model": qa.model,
                "estimated_cost_usd": qa.estimated_cost_usd,
                "answer": qa.answer,
                "answer_chars": len(qa.answer),
                "wav_path": str(wav_path),
                "mp4_path": str(mp4_path),
                "audio_duration_sec": tts_res.duration_sec,
                "tts_elapsed_sec": tts_res.elapsed_sec,
                "video_duration_sec": round(duration, 3),
                "sample_feedback": {
                    "learner_answer": sample_learner,
                    "score": fb.score,
                    "provider": fb.provider,
                    "feedback_text": fb.feedback_text,
                    "covered_points": list(fb.covered_points),
                    "missing_points": list(fb.missing_points),
                },
            }
        )
        print(
            f"[{item.id}] provider={qa.provider} chars={len(qa.answer)} "
            f"audio={tts_res.duration_sec:.2f}s (tts={tts_res.elapsed_sec*1000:.1f}ms) -> {mp4_path.name}"
        )

    manifest = {
        "total_items": len(results),
        "length": args.length,
        "total_deepseek_spent_usd": round(llm_client.spent_usd, 6),
        "budget_cap_usd": llm_client.max_budget_usd,
        "items": results,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
