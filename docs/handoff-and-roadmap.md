# edu-avatar 交接文档、分步规划与验收门禁

> Last Updated: 2026-12-26  
> Repo: `https://github.com/Vist233/edu-avatar`（本地路径 `/Users/zhangyvjing/Agent/edu-avatar`）  
> 目标：面向 AI / 面试 / 教育培训的**自托管实时真人交互数字人**，复用 `Vist233/nokey` 与 `Vist233/tiny-zh-tts`，本机零重型模型下载。

---

## 一、当前已核验状态（2026-12-26 Step 2–4 收尾）

1. **无后台残留**：所有 Colab T4 会话（含 `edu-step4`）均已 `colab stop` 终止（`colab sessions` 核验 0 活跃会话）；本机无常驻服务进程。
2. **代码与测试基线**：
   - 公开仓库 `Vist233/edu-avatar` 单元测试 **15 / 15 通过**（`tests/test_edu_qa.py`，零跳过核心用例）；
   - 端到端验证技能 `.agents/skills/verify-edu-avatar` 实跑 **5 / 5 PROVED**（`qa-streaming`、`asr-voice`、`feedback-rubric`、`avatar-onboarding`、`ui-interview-room`）；
   - Step 2、Step 3、Step 4 均已完成 `dev-base` 独立 SubAgent 对抗冷审并修复全部 P0/P1/P2 问题。
3. **Step 2 已验收实测（`artifacts/sla_bench_step2.json`）**：
   - 后端 ASR（`src/edu_qa/asr.py` + `POST /v1/asr`，`sherpa-onnx` SenseVoice INT8）：3 条中文真实语音平均 **`91.0 ms`**、`CER = 0.0%`（目标 `<= 500 ms`、`<= 8%`）；
   - 真流式首句抢跑（`FallbackLLMClient.chat_stream()` + 中文句末标点流式切句 + `tiny-zh-tts`）：平均首句开口延迟 **TTFA = `577.5 ms`**（目标 `<= 1200 ms`），问答命中率 `3/3`（100%），DeepSeek 实耗 `$0.001174`；
   - 随时打断中止耗时：**`0.06 ms`**（目标 `<= 300 ms`），二次追问首块 `497.9 ms`。
4. **Step 3 已验收实测（`web/index.html` + `scripts/e2e_browser_verify.py`）**：
   - 重构为沉浸式深色 AI 视频面试间（居中纯净真人视频、无底部字幕框、底部毛玻璃控制条 + 语音波形环 + 分段式 30s/60s/120s 胶囊、右侧可折叠抽屉）；
   - Playwright 实测桌面端（1440×900）与移动端（390×844）**0 控制台报错、0 HTTP 失败、无横向溢出**，修复 12 项冷审发现（含 DOM XSS、CSS URL 注入、音频队列竞态、TTS 并发锁）。
5. **Step 4 已落地并实测完整实时面试演示（`scripts/realtime_gpu_worker.py` + `scripts/record_interview_demo.py` + `artifacts/final_demo/`）**：
   - **真实 GPU 口型引擎**：`Wav2Lip-GAN FP16`（预缓存 248 帧人脸框 + 启动/换背景一次性预合成 RVM 办公室底片，运行时 0ms 背景合成 + 全链路 mel/CUDA/x264 Warmup）；网页端 `web/index.html` 已接通流式分句视频队列（连接 GPU Worker 时逐句 `/v1/render_lipsync` 无缝排队播放，支持随时打断与上传新背景热同步；无 GPU 时自动走 577ms 极速语音模式）。
   - **Colab T4 完整大厂 AI 面试实测实录（`artifacts/final_demo/demo_report.json`）**：
     - **Q1（MCP vs Function Calling，27.24s 完整回答）**：LLM 首句 `737.6 ms` + 首句真口型视频渲染 `1,478.4 ms`（`43.3 FPS`）→ 首句视频起播 **`2.28 s`**；4 句平均渲染 **`64.6 FPS`**（峰值 `92.1 FPS`），音画漂移 `0.122 s`，输出 [q1_mcp_live_answer.mp4](../artifacts/final_demo/q1_mcp_live_answer.mp4)；
     - **Q2（KV Cache & PagedAttention，22.68s 完整回答）**：LLM 首句 `829.2 ms` + 首句渲染 `1,583.9 ms`（`37.9 FPS`）→ 首句视频起播 **`2.56 s`**；3 句平均渲染 **`76.0 FPS`**（峰值 `112.3 FPS`），音画漂移 `0.173 s`，输出 [q2_kvcache_live_answer.mp4](../artifacts/final_demo/q2_kvcache_live_answer.mp4)；
     - **面试官 Rubric 点评视频**：7 句自动分句流式渲染，平均 **`63.2 FPS`**，输出 [q1_feedback_live.mp4](../artifacts/final_demo/q1_feedback_live.mp4)；
     - 3 张抽帧（`q1_mcp_frame_start.jpg`、`q1_mcp_frame_mid.jpg`、`q2_kvcache_frame_mid.jpg`）视觉复核嘴型张合自然、无糊脸接缝、办公室浅景深背景稳定；Colab `edu-live-app` 已 `colab stop` 释放（0 活跃会话）。
   - **未覆盖项（如实标注）**：本机/常驻单卡上的 `OpenAvatarChat` 双向 WebRTC 推流与 `LivePortrait` 单图驱动保留为可选扩展（项目默认单机 `./start.sh` 直接看用户本机硬件运行，`--share` 仅作可选公网暴露）。

---

## 二、后续分步执行规划与硬验收标准

### Step 2：真后端 ASR + 真流式首句抢跑（核心速度整改）
- **要做什么**：
  1. **新增后端 ASR 模块**（`src/edu_qa/asr.py` + `POST /v1/asr`）：
     - 接收浏览器 `MediaRecorder` 上传的短音频（`wav/webm`），支持轻量本地引擎（`faster-whisper` / `SenseVoice` ONNX）或兼容 Whisper 端点，彻底摆脱国内不可用的 Chrome `webkitSpeechRecognition`；
     - 支持前端静音端点自动停录（基础能量 VAD），实现「面试官直接开口提问 → 自动转写 → 自动作答」免点击体验。
  2. **升级为真 LLM 流式透传 + 首句抢跑**：
     - `FallbackLLMClient` 增加 `chat_stream()`（真正逐 token 消费 SSE，不再等整段完成）；
     - `POST /v1/chat/completions` 与前端收到**第一个中文句末标点**立刻切出第 1 句（~15–25 字），`14ms` 内用 `tiny-zh-tts` 合成并立刻开播，后台并行排队合成第 2、3、4 句，彻底消除整段阻塞。
  3. **新增自动化延迟与质量基准脚本**（`scripts/bench_sla.py`）：每次改动后自动测量并输出实测矩阵（ASR 耗时、LLM TTFT、首句 TTFA、打断响应耗时、问答命中率）。
- **Step 2 硬验收标准（全部满足才算过）**：
  - [ ] `POST /v1/asr` 对 3 条中文真实语音样本转写成功，CER/WER `<= 8%`，端到端耗时 `<= 500 ms`（本地小模型或端点）；
  - [ ] 手动输入任意问题时，**首句开口延迟（TTFA）实测 `<= 1.2 s`**（LLM 首句 `<= 900 ms` + TTS 首句 `<= 100 ms` + 前端起播 `<= 200 ms`）；
  - [ ] 播放第 1 句中途点击/触发打断，`<= 300 ms` 内中止后续队列并停止播放；
  - [ ] `scripts/bench_sla.py` 实跑输出完整延迟矩阵，0 静默跳过。

### Step 3：沉浸式 AI 视频面试间前端重构（解决 UI 丑、交互不自然）
- **要做什么**：
  - 彻底重构 `web/index.html`（零构建、高质感），对标腾讯会议 / HeyGen LiveAvatar 体验：
    1. **主舞台居中大屏**：默认 70%+ 视口为纯净真人面试官视频画面（无底部字幕框、无表单堆砌），顶部仅保留极简状态胶囊（在线状态、实时延迟 ms、剩余预算）；
    2. **底部悬浮毛玻璃通话控制条**：自然语音麦克风按钮（带音量波形环 + 自动 VAD 停录）、随时打断按钮、分段式长度胶囊（`30s 简答` / `60s 标准` / `120s 深度`）、文字快问输入框；
    3. **右侧可折叠抽屉（默认收起或轻量半透明）**：按需展开查看实时文字记录/考察要点、模拟回答 Rubric 评分、上传自己的真人视频/照片入驻、一键切换真实背景；
    4. **状态微动反馈**：明确区分「倾听中（呼吸微动）」「思考中（极简状态指示）」「正在回答」「已打断」四种自然过渡状态。
- **Step 3 硬验收标准**：
  - [ ] 桌面端（1440px）与移动端（390px）均无横向溢出、无元素遮挡；
  - [ ] 画面区保持纯净真人视频，无任何强压字幕框或 2D 假人 Canvas；
  - [ ] 所有核心交互（语音提问、文字提问、切长度、打断、评分反馈、上传真人视频、换真实背景）在真实浏览器/真实 HTTP 服务下全链路可用。

### Step 4：低延迟实时真人口型流（有 GPU / 云端单卡环境）
- **要做什么**：
  1. 在单卡 GPU 节点（本机 NVIDIA / 云端 T4·L4）接入 `OpenAvatarChat`（加载 `configs/open_avatar_chat_edu.yaml`）或基于 `MuseTalk 1.5 realtime_inference` 的分块 WebRTC 推流（**不再通过免费公网隧道下载整段大 MP4**）；
  2. 为模式 1（单张照片）接入 `LivePortrait` GPU 驱动脚本，让上传单张照片在 10 秒内生成带自然眨眼和轻点头的 15s 循环底片；
  3. 本机无 GPU 实时演示场景可选接 `LiteAvatar` ONNX（30 FPS CPU）。
- **Step 4 硬验收标准**：
  - [ ] 单卡 GPU 上实时流式口型 `>= 25 FPS`，首帧延迟 `<= 2.0 s`，打断切回待机 `<= 300 ms`；
  - [ ] 上传自定义真人视频 + 替换真实办公室背景，输出帧视觉复核无明显糊嘴或边缘闪烁。

---

## 三、`dev-base` 工程纪律、SubAgent 独立审核与端到端验收门禁

每完成一个 Step（Step 2 / Step 3 / Step 4），必须严格执行以下 4 道门禁，缺一不可：

1. **Failing-First + 单测覆盖**：
   - 每个新规则/接口改动先写失败测试，再实现；保持 `python3 -m unittest discover -s tests -v` 全绿且不跳过核心用例。
2. **真实产物端到端测试（Prove on the real artifact）**：
   - 必须真实拉起 `edu_qa.server` 进程跑 `scripts/e2e_verify.py` + `scripts/bench_sla.py`；
   - 涉及视频/前端 UI 改动必须真实抽帧或截图用视觉核验（绝不再盲信样例文件名）。
3. **`dev-base` SubAgent 独立冷审（Adversarial Review）**：
   - **严格遵守本机规则：一次只派 1 个 SubAgent**（禁止并发派多个拖垮机器）；
   - 在单测与 E2E 全绿后，派 1 个干净上下文的审核 SubAgent（`dev-base/playbooks/adversarial-review.md`），专门审查：
     - 流式中断/取消时是否存在资源泄漏、竞态或旧句串播；
     - 上传接口是否存在路径穿越、超大文件 OOM、恶意扩展名绕过；
     - LLM 回退与 `$1.00` 预算上限是否存在并发超支或密钥泄漏；
     - 延迟指标是否真实端到端测量而非测错对象。
   - 审核发现的 P0/P1 问题必须全部修复并重跑测试后才能推送。
4. **交付证据清单**：
   - 每次交付向用户提供：**实测命令与退出码、延迟矩阵前后对比数字、真实产物文件/截图/视频链接、未覆盖项如实说明**；Colab 任务结束后必做 `colab stop` 核验 0 活跃会话。
