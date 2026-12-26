# edu-avatar

自研开源实时交互数字人（面向 AI / 培训 / 教育场景的标准问答与反馈系统）。

## 核心设计原则

1. **完全自托管 / 开源栈**：不依赖第三方商业数字人 SaaS API。
2. **业务大脑与音视频管线解耦**：
   - **可复用层（直接复用成熟开源）**：WebRTC 全双工传输、VAD 语音端点检测与打断（Barge-in）、流式 ASR、流式 TTS、嘴型合成渲染器（LiteAvatar / MuseTalk）。
   - **自研核心层（`src/edu_qa/`）**：面向教育/培训的**标准问答引擎（FAQ 强匹配 + RAG 约束 + 越界拒答）**与**学习反馈闭环**，对外暴露 OpenAI 兼容流式接口，可无缝接入 `OpenAvatarChat`、`Pipecat` 或 `LiveTalking`。
3. **先定方案再下模型**：所有大模型权重放 `models/`（已 `.gitignore`），上游参考代码放 `third_party/`，避免盲目拉取数十 GB 权重。

## 目录结构

```text
edu-avatar/
├── README.md
├── docs/
│   └── architecture-comparison.md   # 开源双管线语音 + 嘴型合成选型对比与硬件约束分析
├── data/
│   └── sample_curriculum.json       # 培训/教育标准问答与反馈评分示例库
├── src/
│   └── edu_qa/
│       ├── __init__.py
│       ├── engine.py                # 标准问答匹配、越界拒答与反馈生成引擎
│       └── server.py                # OpenAI 兼容 API 适配层（供语音/数字人管线直连）
├── tests/
│   └── test_edu_qa.py               # 离线单元测试
├── third_party/                     # 选型确认后拉取的上游开源语音/数字人框架
└── models/                          # 本地权重目录（不入 Git）
```

## 快速验证（无需下载任何模型）

```bash
python3 -m unittest discover -s tests -v
```

启动本地 OpenAI 兼容的标准问答服务（默认端口 `8090`）：

```bash
PYTHONPATH=src python3 -m edu_qa.server --port 8090
```

## 下一步

查看 [架构与开源选型对比](docs/architecture-comparison.md)，确认以下两项后即可拉取对应开源管线与轻量模型进入联调：
1. **运行硬件**：本机 Apple M3 (16GB) 优先，还是部署到带 NVIDIA GPU 的服务器？
2. **主框架选择**：`OpenAvatarChat + LiteAvatar`（开箱即用、M3 CPU 可跑 30fps）还是 `Pipecat + 自接嘴型渲染`（双管线控制最细）？
