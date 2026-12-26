# edu-avatar

自研开源实时交互数字人（面向 AI / 面试 / 教育培训的标准问答与反馈系统），最大化复用 [Vist233/nokey](https://github.com/Vist233/nokey) 与 [Vist233/tiny-zh-tts](https://github.com/Vist233/tiny-zh-tts)，零商业数字人 API 依赖。

## 架构与复用

```text
用户提问（网页文字 / 麦克风 / OpenAvatarChat WebRTC 全双工语音）
   │
   ▼
[edu-avatar · src/edu_qa/]
   ├── data/interview_bank.json      10 道 2025–2026 大厂高频 AI/LLM/Agent 面试题与考点 Rubric
   ├── 长度可控口语提示词              short (~30s) / medium (~60s) / detailed (~120s)，自动去 Markdown
   ├── LLM 自动回退链                  1) Vist233/nokey (localhost:4141/v1, auto)
   │                                  2) DEEPSEEK_API_KEY (硬预算上限 <= $1.00)
   │                                  3) 离线确定性标准要点兜底
   └── 面试反馈闭环 (/v1/feedback)     要点覆盖率打分 + 遗漏纠偏 + 面试官追问
   │
   ▼
[Vist233/tiny-zh-tts] (< 1 MiB ONNX INT8，单核 CPU ~370× 实时，可随时替换其他 TTS)
   │
   ▼
[数字人呈现]
   ├── 网页版即开即用（web/index.html，内置音频驱动口型、随时打断、长度切换、评分反馈）
   ├── 离线批量合成 MP4（scripts/generate_qa_pack.py & colab/edu_avatar_colab.ipynb）
   └── 实时双管线打断对接（configs/open_avatar_chat_edu.yaml → OpenAvatarChat）
```

## 快速启动网页版（本机开箱即用，支持远程暴露端口）

```bash
cd edu-avatar
./start.sh                    # 本机启动：http://127.0.0.1:8090
./start.sh --with-nokey       # 同时启动 Vist233/nokey 免 Key 免费端点 (:4141)
./start.sh --host 0.0.0.0     # 绑定全网卡，供局域网/远程浏览器直接访问
./start.sh --share            # 自动通过 cloudflared 暴露公网 HTTPS 浏览器入口
```
未启动 `nokey` 时会自动回退到 `DEEPSEEK_API_KEY`（默认硬上限 `$1.00`）；无 Key 时降级离线标准题库。

浏览器打开后即可直接使用：
- 点击或输入任意面试/技术问题，切换 **简短 / 标准 / 详细** 长度；
- 点击 **打断 / 停止** 可随时中止语音与视频；
- 点击 **替换真实背景** 可上传任意实拍背景；
- 切换到 **模拟回答与评分反馈** 标签页提交自己的回答，获取大厂考点打分与语音点评。

## 批量合成问答音频与口型视频

```bash
python3 scripts/generate_qa_pack.py --count 5 --length short --max-budget-usd 1.0
```
产物输出至 `artifacts/qa_pack/`（已 `.gitignore`）：
- `manifest.json`：问题、不同长度回答、模型来源、花费与样例反馈；
- `audio/*.wav`：`tiny-zh-tts` 24 kHz 语音；
- `videos/*.mp4`：25 fps 音画同步口型 + 字幕视频。

如需在 **Google Colab** 上零本机占用运行并打包下载 `qa_videos.zip`，直接打开 [colab/edu_avatar_colab.ipynb](colab/edu_avatar_colab.ipynb)。

## 对接实时双管线语音打断（OpenAvatarChat）

本仓库通过标准 OpenAI 兼容接口（`/v1/chat/completions`，支持按中文标点流式 SSE 分句）与 [OpenAvatarChat](https://github.com/HumanAIGC-Engineering/OpenAvatarChat) 解耦对接。将 [configs/open_avatar_chat_edu.yaml](configs/open_avatar_chat_edu.yaml) 放入 `OpenAvatarChat/config/` 并启动即可复用其 WebRTC + Silero-VAD 全双工打断与 LiteAvatar/MuseTalk 渲染。

## 运行测试

```bash
python3 -m unittest discover -s tests -v
python3 scripts/e2e_verify.py
```

## 文档导航

- [交接规划、验收标准与 SubAgent 审核门禁](docs/handoff-and-roadmap.md)
- [场景拆解、硬指标 SLA 与真实延迟实测矩阵](docs/metrics-and-test-spec.md)
- [统一系统架构与四模式设计](docs/system-architecture.md)
- [开源双管线语音与嘴型合成选型对比](docs/architecture-comparison.md)
