# `edu-avatar` Feature Map

| Feature | Surface | Evidence File | Pass Criterion |
|---|---|---|---|
| `qa-streaming` | `POST /v1/chat/completions` (`stream: true/false`) | `evidence/qa_streaming.json` | `short < detailed`, zero Markdown, SSE `[DONE]` |
| `asr-voice` | `POST /v1/asr` (`audio/wav` + `audio/webm`) | `evidence/asr_voice.json` | CER `<= 8%`, HTTP `<= 500ms`, `.m3u8` returns 400 |
| `feedback-rubric` | `POST /v1/feedback` | `evidence/feedback_rubric.json` | `score >= 0.5`, non-empty `feedback_text` |
| `avatar-onboarding` | `POST /v1/avatar/onboard`, `GET /v1/profile` | `evidence/avatar_onboarding.json` | 25fps `ftyp` MP4 served, no local paths leaked |
| `ui-interview-room` | `GET /` (Playwright 1440×900 & 390×844) | `evidence/ui_*.png` | 0 overflow, 0 console/HTTP errors, barge-in & idle recovery |
