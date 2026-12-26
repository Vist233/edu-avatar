# edu-avatar 统一系统架构与四模式设计

## 1. 设计原则：入驻预处理（Stage A）与实时问答交互（Stage B）彻底解耦

所有数字人形态（单张照片、真人视频、可替换真实背景、离线批量视频）在实时交互阶段共用**同一套流式引擎**，差异全部收敛在上传入驻阶段的一次性预处理。

```text
[Stage A: 数字人入驻（上传时只跑 1 次）]
  模式 1（单张真人照） ──► LivePortrait + 15s 自然眨眼模板 ──┐
                                                             ▼
  模式 2（真人实拍视频）──► ffmpeg Ping-Pong 无缝 25fps 循环底片 (idle_loop.mp4)
                                                             │
                         ┌───────────────────────────────────┴───────────────────────────────────┐
                         ▼                                                                       ▼
            MuseTalk 1.5 预计算缓存                                                       RVM 离线抠图缓存
       (DWPose + Face-Parsing + VAE Latent)                                              (前景帧 + Alpha)
                         │                                                                       │
  模式 3（真实背景图）───┴───────────────────────────────────► [Avatar Asset 包] ◄───────────────┘

[Stage B: 实时问答与全双工打断（所有模式 100% 共用）]
  浏览器 / 远程公网端口 (./start.sh --share)
     │ WebRTC / 麦克风 / 文本 / 随时打断
     ▼
  OpenAvatarChat (Silero-VAD + AEC + SenseVoice ASR)
     ▼
  edu-avatar/src/edu_qa/ (:8090/v1)
     ├── 长度可控提示词 (short 30s / medium 60s / detailed 120s)
     ├── Vist233/nokey (:4141) → DEEPSEEK_API_KEY (≤$1) → 离线标准题库
     ├── 面试反馈打分 (/v1/feedback)
     └── 中文标点 SSE 分句流式输出
     ▼
  Vist233/tiny-zh-tts (<1MB ONNX, ~30ms 出首句 24kHz WAV)
     ▼
  MuseTalk 1.5 实时流式口型 (单卡 GPU 25-30 FPS) + 真实背景热融合 (<2ms/帧)
     ▼
  WebRTC 同步推回纯净 AI 面试官画面（无字幕条）
```

## 2. 硬件实测边界（2026-12-26 Colab T4 / CPU 实测）

| 模块 | Colab T4 GPU 实测 | CPU 实测 | 选型结论 |
| --- | --- | --- | --- |
| `Wav2Lip-GAN` | `307.0 FPS` (`3.3 ms/帧`) | `8.4 FPS` | 96×96 口型偏糊，仅作轻量对比基线 |
| `MuseTalk 1.5` | 25–30 FPS（预缓存实时流） | 不可实时 | **首选高清真人口型引擎（256×256 潜空间重绘）** |
| `LiteAvatar` (ONNX) | 30+ FPS | **30 FPS** | **纯 CPU 无 GPU 环境唯一实时候选** |
| `RVM-MobileNetV3` (512²) | `88.7 FPS` (`11.3 ms/帧`) | `8.3 FPS` | GPU 可实时；CPU 走入驻离线预抠 + 线上纯 Alpha 合成 (`>200 FPS`) |
| `Vist233/tiny-zh-tts` | — | **`~300–367×` 实时** | 全平台毫秒级，零瓶颈 |

## 3. 自部署接口总览

- `GET /`：纯净 AI 视频面试间网页版（无字幕条，支持上传真人视频/照片、替换真实背景、切回答长度、随时打断、模拟面试打分）。
- `POST /v1/avatar/onboard`：统一入驻接口，上传真人照片或视频自动生成标准化 `25fps` 无缝循环底片并登记。
- `POST /v1/upload/avatar` / `POST /v1/upload/background`：上传自定义真人底片与真实背景图。
- `POST /v1/chat/completions`：OpenAI 兼容流式分句接口，供 `OpenAvatarChat` / `LiveTalking` / 网页端直连。
- `POST /v1/feedback`：按大厂面试 Rubric 输出覆盖度得分、遗漏点与口语点评。
- `POST /v1/tts`：调用 `tiny-zh-tts` 实时返回 24kHz WAV。
