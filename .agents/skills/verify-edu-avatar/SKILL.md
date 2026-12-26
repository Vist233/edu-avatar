---
name: verify-edu-avatar
description: Real-artifact end-to-end verification driver for edu-avatar (isolated HTTP server, ASR, true SSE streaming, tiny-zh-tts, Rubric feedback, avatar onboarding, and Playwright UI screenshots).
---

# Verify `edu-avatar`

Drives the real `edu_qa.server` binary on an isolated ephemeral port and temporary uploads directory, exercises every user-facing feature end to end, and writes verifiable evidence under `$RUN_DIR/evidence/`.

## 1. Launch

```bash
RUN_DIR="$(mktemp -d /tmp/verify-edu-avatar.XXXXXX)"
.agents/skills/verify-edu-avatar/scripts/launch "$RUN_DIR"
```

- Starts `python -m edu_qa.server --host 127.0.0.1 --port <free-port> --uploads-dir "$RUN_DIR/uploads" --offline` (zero paid LLM calls by default; pass `--live` as 2nd arg to benchmark live DeepSeek/nokey).
- Readiness signal: `GET /health` returns HTTP 200 with `"status": "ok"`.
- Saves `$RUN_DIR/state.json` (`pid`, `port`, `base_url`, `uploads_dir`).

## 2. Doctor

```bash
.agents/skills/verify-edu-avatar/scripts/doctor "$RUN_DIR"
```

- Read-only check verifying `kill -0 <pid>`, `GET /health`, `tts_available`, `asr_available`, and `items >= 10`.

## 3. Drive

```bash
.agents/skills/verify-edu-avatar/scripts/drive "$RUN_DIR"
```

Exercises every mapped feature against the live HTTP server and headless Chromium:
- `qa-streaming`: `short / medium / detailed` length control, true SSE chunk delivery, Markdown stripping.
- `asr-voice`: `POST /v1/asr` with both WAV and browser WebM/Opus (`ffmpeg` path), plus `.m3u8` security rejection.
- `feedback-rubric`: `POST /v1/feedback` candidate scoring & key point breakdown.
- `avatar-onboarding`: `POST /v1/avatar/onboard` photo -> 25fps H.264 loop + `GET /v1/profile` sanitization check.
- `ui-interview-room`: Headless Playwright desktop `1440x900` + mobile `390x844`, barge-in stop, autoSpeak-off idle recovery, 0 console errors, 0 failed HTTP responses, real PNG screenshots.

## 4. Evidence

Saved under `$RUN_DIR/evidence/`:
- `summary.json` — per-feature `PROVED` / `FAILED` verdicts, measured latencies, and counts.
- `qa_streaming.json` — SSE chunks & length char counts.
- `asr_voice.json` — WAV + WebM transcripts, CER, and HTTP ms.
- `feedback_rubric.json` — score, covered/missing points.
- `avatar_onboarding.json` — onboarded asset metadata & MP4 header check.
- `ui_desktop_stage.png`, `ui_desktop_drawer.png`, `ui_mobile_stage.png` — real browser screenshots.

Pass criterion: every feature in `summary.json` is `"PROVED"` and exit code is `0`.

## 5. Cleanup

```bash
.agents/skills/verify-edu-avatar/scripts/cleanup "$RUN_DIR"
```

Stops only the `pid` recorded in `$RUN_DIR/state.json` while preserving `$RUN_DIR/evidence/`.
