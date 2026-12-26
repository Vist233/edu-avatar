import json
import pathlib
import sys
import threading
import unittest
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edu_qa.engine import EduQAEngine
from edu_qa.llm_client import BudgetExceededError, FallbackLLMClient
from edu_qa.prompts import parse_length_directive, sanitize_for_speech, split_for_streaming
from edu_qa.server import build_handler
from edu_qa.tts import TinyZhTTSAdapter
from http.server import ThreadingHTTPServer


class FakeFallbackClient(FallbackLLMClient):
    """Deterministic stub to test nokey -> DeepSeek fallback & budget cap without network."""

    def __init__(self, fail_nokey: bool = False, deepseek_reply: str = "DeepSeek回答", **kwargs) -> None:
        super().__init__(enable_remote=True, **kwargs)
        self.fail_nokey = fail_nokey
        self.deepseek_reply = deepseek_reply
        self.calls: list[tuple[str, str]] = []

    def _post_chat(self, base_url, api_key, model, messages, max_tokens, temperature):
        self.calls.append((base_url, model))
        if "4141" in base_url:
            if self.fail_nokey:
                raise OSError("nokey connection refused")
            return {"model": "nokey-auto", "choices": [{"message": {"content": "**核心结论**：这是 nokey 回答。"}}]}
        return {
            "model": model,
            "choices": [{"message": {"content": self.deepseek_reply}}],
            "usage": {"prompt_tokens": 200, "completion_tokens": 120},
        }


class TestEduQAEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = EduQAEngine.from_json(ROOT / "data" / "interview_bank.json")

    def test_matches_real_interview_questions(self) -> None:
        cases = [
            ("Agent 和普通 ChatBot、Prompt Chain 的区别是什么？", "agent-01"),
            ("ReAct 框架落地有哪些痛点怎么解？", "agent-02"),
            ("MCP 协议和 Function Calling 有什么不同？", "agent-04"),
            ("对比 PPO DPO 和 GRPO 的区别", "llm-01"),
            ("KV Cache 显存怎么算，PagedAttention 解决了什么？", "llm-02"),
            ("传统 RAG 痛点和 Advanced RAG 优化手段", "rag-01"),
            ("实时交互数字人为什么必须做全双工打断？", "sys-01"),
        ]
        for query, expected_id in cases:
            res = self.engine.answer_question(query)
            self.assertTrue(res.matched, msg=f"Failed to match: {query}")
            self.assertEqual(res.item_id, expected_id, msg=f"Wrong match for {query}: {res.item_id}")

    def test_adjustable_length_profiles(self) -> None:
        short_res = self.engine.answer_question("什么是 MCP 协议？", length="short")
        med_res = self.engine.answer_question("什么是 MCP 协议？", length="medium")
        det_res = self.engine.answer_question("什么是 MCP 协议？", length="detailed")
        self.assertEqual(short_res.length, "short")
        self.assertEqual(med_res.length, "medium")
        self.assertEqual(det_res.length, "detailed")
        self.assertLess(len(short_res.answer), len(det_res.answer))

        inferred, cleaned = parse_length_directive("[detailed] 讲讲 KV Cache")
        self.assertEqual(inferred, "detailed")
        self.assertEqual(cleaned, "讲讲 KV Cache")

    def test_speech_sanitizer_and_sentence_splitter(self) -> None:
        dirty = "## 结论\n**第一**，用 `RAG` 降低幻觉。\n- 第二，加 $O(N)$ 缓存！"
        clean = sanitize_for_speech(dirty)
        self.assertNotIn("##", clean)
        self.assertNotIn("**", clean)
        self.assertNotIn("`", clean)
        self.assertNotIn("$", clean)
        chunks = split_for_streaming(clean)
        self.assertGreaterEqual(len(chunks), 2)

    def test_strict_kb_refuses_out_of_scope(self) -> None:
        res = self.engine.answer_question("明天北京天气怎么样？", strict_kb=True)
        self.assertFalse(res.matched)
        self.assertEqual(res.mode, "refusal")

    def test_nokey_primary_and_deepseek_fallback_with_budget_cap(self) -> None:
        # Primary nokey succeeds
        c1 = FakeFallbackClient(fail_nokey=False, deepseek_api_key="test-key")
        eng1 = EduQAEngine.from_json(ROOT / "data" / "interview_bank.json", llm_client=c1)
        r1 = eng1.answer_question("讲讲 MCP 协议", length="short")
        self.assertEqual(r1.provider, "nokey")
        self.assertNotIn("**", r1.answer)
        self.assertEqual(r1.estimated_cost_usd, 0.0)

        # nokey fails -> falls back to DeepSeek
        c2 = FakeFallbackClient(fail_nokey=True, deepseek_api_key="test-key", max_budget_usd=1.0)
        eng2 = EduQAEngine.from_json(ROOT / "data" / "interview_bank.json", llm_client=c2)
        r2 = eng2.answer_question("讲讲 MCP 协议", length="short")
        self.assertEqual(r2.provider, "deepseek")
        self.assertGreater(r2.estimated_cost_usd, 0.0)
        self.assertLess(c2.spent_usd, 1.0)

        # Exceeding budget cap raises BudgetExceededError before sending paid call
        c3 = FakeFallbackClient(fail_nokey=True, deepseek_api_key="test-key", max_budget_usd=0.00001)
        with self.assertRaises(BudgetExceededError):
            c3.chat([{"role": "user", "content": "请详细解释 KV Cache"}], max_tokens=500)

    def test_evaluates_learner_feedback(self) -> None:
        fb = self.engine.evaluate_learner_answer(
            "agent-01",
            "ChatBot 是开环文本生成不交互，Agent 是闭环决策系统，能根据工具返回的真实反馈动态调整下一步路径。",
        )
        self.assertGreaterEqual(fb.score, 0.5)
        self.assertGreaterEqual(len(fb.covered_points), 2)
        self.assertTrue(fb.feedback_text)

    def test_http_server_contracts_and_sse_streaming(self) -> None:
        import tempfile

        tts = TinyZhTTSAdapter()
        with tempfile.TemporaryDirectory() as tmp_uploads:
            server = ThreadingHTTPServer(
                ("127.0.0.1", 0),
                build_handler(self.engine, tts, uploads_dir=pathlib.Path(tmp_uploads)),
            )
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            try:
                with opener.open(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
                    health = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(health["status"], "ok")
                    self.assertGreaterEqual(health["items"], 10)

                with opener.open(f"http://127.0.0.1:{port}/", timeout=5) as resp:
                    html = resp.read().decode("utf-8")
                    self.assertIn("edu-avatar", html)

                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=json.dumps(
                        {
                            "model": "edu-qa-short",
                            "stream": True,
                            "messages": [{"role": "user", "content": "什么是 MCP 协议？"}],
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(req, timeout=5) as resp:
                    body = resp.read().decode("utf-8")
                    self.assertIn("data: [DONE]", body)
                    self.assertIn("chat.completion.chunk", body)

                # Verify self-hosted user avatar video upload & profile persistence
                up_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/upload/avatar",
                    data=b"\x00\x00\x00\x18ftypmp42testvideo",
                    headers={"X-Filename": "my_interviewer.mp4"},
                    method="POST",
                )
                with opener.open(up_req, timeout=5) as resp:
                    up_body = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(up_body["ok"])
                    self.assertTrue(up_body["profile"]["avatar_is_video"])
                    self.assertEqual(up_body["url"], "/uploads/avatars/my_interviewer.mp4")

                with opener.open(f"http://127.0.0.1:{port}/uploads/avatars/my_interviewer.mp4", timeout=5) as resp:
                    self.assertIn(b"ftypmp42", resp.read())
            finally:
                server.shutdown()
                server.server_close()

    def test_tiny_zh_tts_synthesis_if_present(self) -> None:
        tts = TinyZhTTSAdapter()
        if not tts.is_available():
            self.skipTest("tiny-zh-tts not available locally")
        res = tts.synthesize("你好，这是大厂面试数字人标准回答测试。")
        self.assertEqual(res.sample_rate, 24000)
        self.assertGreater(res.duration_sec, 0.5)
        self.assertTrue(res.wav_bytes.startswith(b"RIFF"))

    def test_real_background_alpha_compositing(self) -> None:
        import importlib.util
        import numpy as np

        spec = importlib.util.spec_from_file_location(
            "replace_background", ROOT / "scripts" / "replace_background.py"
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        fg = np.full((8, 8, 3), 200, dtype=np.uint8)
        bg = np.full((8, 8, 3), 40, dtype=np.uint8)
        alpha = np.zeros((8, 8), dtype=np.float32)
        alpha[:4, :] = 1.0  # top half foreground, bottom half real background
        out = mod.composite_frame(fg, alpha, bg, match_color=True)
        self.assertEqual(out.shape, (8, 8, 3))
        self.assertTrue(np.all(out[4:, :] == 40))
        self.assertGreater(float(out[:4, :].mean()), 150.0)

    def test_avatar_onboarding_photo_to_25fps_idle_loop(self) -> None:
        import tempfile
        from edu_qa.onboarding import AvatarOnboardingManager

        src_photo = ROOT / "assets" / "real_interviewer.jpg"
        if not src_photo.is_file():
            self.skipTest("real_interviewer.jpg not present")
        with tempfile.TemporaryDirectory() as tmp:
            mgr = AvatarOnboardingManager(uploads_dir=pathlib.Path(tmp))
            asset = mgr.onboard(src_photo, run_ffmpeg=True)
            self.assertEqual(asset.source_type, "photo")
            self.assertEqual(asset.status, "ready")
            loop_file = pathlib.Path(asset.idle_loop_path)
            self.assertTrue(loop_file.is_file())
            self.assertIn(b"ftyp", loop_file.read_bytes()[:24])
            self.assertEqual(len(mgr.list_assets()), 1)

    def test_true_streaming_yields_first_sentence_before_completion(self) -> None:
        """Step 2 failing-first: first sentence must be yielded before final tokens arrive."""
        gate = threading.Event()

        class SlowStreamClient(FallbackLLMClient):
            def __init__(self) -> None:
                super().__init__(enable_remote=True, deepseek_api_key="test-key")

            def _iter_sse_deltas(self, base_url, api_key, model, messages, max_tokens, temperature):
                if "4141" in base_url:
                    raise OSError("nokey unavailable")
                yield "**MCP** 是标准化工具协议。"
                # Block here until caller proves it already received sentence 1
                if not gate.wait(timeout=2.0):
                    raise TimeoutError("caller did not receive first sentence before stream finished")
                yield "第二句讲工程落地细节。"

        eng = EduQAEngine.from_json(ROOT / "data" / "interview_bank.json", llm_client=SlowStreamClient())
        stream = eng.answer_question_stream("什么是 MCP 协议？", length="short")
        first = next(stream)
        self.assertIn("MCP", first.text)
        self.assertNotIn("**", first.text)
        self.assertEqual(first.provider, "deepseek")
        gate.set()
        rest = list(stream)
        self.assertGreaterEqual(len(rest), 1)
        self.assertTrue(any("工程落地" in c.text for c in rest))

    def test_concurrent_deepseek_budget_cap_never_overspends(self) -> None:
        """Tier 2 concurrency invariant: parallel paid calls must never bypass max_budget_usd."""
        barrier = threading.Barrier(4)

        class ConcurrentPaidClient(FallbackLLMClient):
            def __init__(self) -> None:
                # Each call with max_tokens=1000 projects ~$0.00042; budget allows at most 2 calls
                super().__init__(enable_remote=True, deepseek_api_key="test-key", max_budget_usd=0.001)
                self.paid_calls = 0
                self._c_lock = threading.Lock()

            def _post_chat(self, base_url, api_key, model, messages, max_tokens, temperature):
                import time

                if "4141" in base_url:
                    raise OSError("nokey down")
                time.sleep(0.05)
                with self._c_lock:
                    self.paid_calls += 1
                return {
                    "model": model,
                    "choices": [{"message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 1000},
                }

        client = ConcurrentPaidClient()
        results: list[str] = []
        res_lock = threading.Lock()

        def worker() -> None:
            barrier.wait()
            try:
                client.chat([{"role": "user", "content": "hi"}], max_tokens=1000)
                with res_lock:
                    results.append("ok")
            except BudgetExceededError:
                with res_lock:
                    results.append("budget_exceeded")

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertLessEqual(client.paid_calls, 2)
        self.assertLessEqual(client.spent_usd, 0.001 + 1e-9)
        self.assertGreaterEqual(results.count("budget_exceeded"), 2)

    def test_asr_module_and_http_endpoint(self) -> None:
        """Step 2 failing-first: POST /v1/asr validates input and transcribes real WAV audio."""
        import tempfile
        import urllib.error
        from edu_qa.asr import ASRAdapter

        asr = ASRAdapter()
        tts = TinyZhTTSAdapter()
        with tempfile.TemporaryDirectory() as tmp_uploads:
            server = ThreadingHTTPServer(
                ("127.0.0.1", 0),
                build_handler(self.engine, tts, uploads_dir=pathlib.Path(tmp_uploads), asr=asr),
            )
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            try:
                # Empty audio must return 400
                empty_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/asr",
                    data=b"",
                    headers={"Content-Type": "audio/wav"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    opener.open(empty_req, timeout=5)
                self.assertEqual(ctx.exception.code, 400)

                if asr.is_available() and tts.is_available():
                    sample = tts.synthesize("什么是内存缓存")
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}/v1/asr",
                        data=sample.wav_bytes,
                        headers={"Content-Type": "audio/wav", "X-Filename": "q.wav"},
                        method="POST",
                    )
                    with opener.open(req, timeout=15) as resp:
                        out = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(out["text"])
                    self.assertLess(out["elapsed_ms"], 5000)

                # Adversarial R2: reject disallowed audio extension like .m3u8
                bad_ext_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/asr",
                    data=b"#EXTM3U\nfile:///etc/passwd",
                    headers={"Content-Type": "application/octet-stream", "X-Filename": "evil.m3u8"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx2:
                    opener.open(bad_ext_req, timeout=5)
                self.assertEqual(ctx2.exception.code, 400)

                # Adversarial R1: invalid UTF-8 JSON returns 400 (no crash)
                bad_utf8 = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=b"\xff\xfe\xfd",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx3:
                    opener.open(bad_utf8, timeout=5)
                self.assertEqual(ctx3.exception.code, 400)
            finally:
                server.shutdown()
                server.server_close()

    def test_stream_budget_settles_on_incomplete_read_and_unstarted_close(self) -> None:
        """Adversarial R3 & R5: HTTPException and unstarted .close() must settle _reserved_usd to 0."""
        import http.client

        class IncompleteReadClient(FallbackLLMClient):
            def __init__(self) -> None:
                super().__init__(enable_remote=True, deepseek_api_key="test-key", max_budget_usd=0.01)

            def _iter_sse_deltas(self, base_url, api_key, model, messages, max_tokens, temperature):
                if "4141" in base_url:
                    raise OSError("nokey down")
                raise http.client.IncompleteRead(b"partial")
                yield ""  # pragma: no cover

        c1 = IncompleteReadClient()
        res = c1.chat_stream([{"role": "user", "content": "hi"}], max_tokens=100)
        self.assertIsNone(res)
        self.assertAlmostEqual(c1._reserved_usd, 0.0, places=9)

        closed_flag = {"closed": False}

        class UnstartedStreamClient(FallbackLLMClient):
            def __init__(self) -> None:
                super().__init__(enable_remote=True, deepseek_api_key="test-key", max_budget_usd=0.01)

            def _iter_sse_deltas(self, base_url, api_key, model, messages, max_tokens, temperature):
                if "4141" in base_url:
                    raise OSError("nokey down")
                try:
                    yield "first"
                    yield "second"
                finally:
                    closed_flag["closed"] = True

        c2 = UnstartedStreamClient()
        pack = c2.chat_stream([{"role": "user", "content": "hi"}], max_tokens=100)
        assert pack is not None
        _, _, stream = pack
        stream.close()  # close without ever calling next()
        self.assertTrue(closed_flag["closed"])
        self.assertAlmostEqual(c2._reserved_usd, 0.0, places=9)

    def test_step4_cached_alpha_compositing_and_worker_http(self) -> None:
        """Step 4: verify real compositor, WAV validation, ffmpeg error paths, and worker HTTP contracts."""
        import importlib.util
        import io
        from pathlib import Path
        import socket
        import tempfile
        import wave
        import cv2
        import numpy as np

        spec = importlib.util.spec_from_file_location(
            "realtime_gpu_worker", ROOT / "scripts" / "realtime_gpu_worker.py"
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # 1. Foreground + background + color-match assertions (R5)
        fg = np.full((16, 16, 3), 210, dtype=np.uint8)
        bg = np.full((16, 16, 3), 30, dtype=np.uint8)
        alpha = np.zeros((16, 16), dtype=np.float32)
        alpha[:8, :] = 1.0
        comp_exact = mod.composite_cached_alpha(fg, alpha, bg, match_color=False)
        self.assertTrue(np.all(comp_exact[:8, :] == 210))
        self.assertTrue(np.all(comp_exact[8:, :] == 30))
        comp_match = mod.composite_cached_alpha(fg, alpha, bg, match_color=True)
        self.assertEqual(comp_match.shape, (16, 16, 3))
        self.assertTrue(np.all(comp_match[8:, :] == 30))
        # Color matching shifts foreground slightly toward darker background (~188)
        self.assertTrue(np.all((comp_match[:8, :] >= 180) & (comp_match[:8, :] <= 195)))

        # 2. PreCachedRVMCompositor invariants & wrap-around (R3, R5)
        comp_obj = mod.PreCachedRVMCompositor(device="cpu")
        with tempfile.TemporaryDirectory() as tmpd:
            bg_img_path = Path(tmpd) / "bg.jpg"
            cv2.imwrite(str(bg_img_path), bg)
            with self.assertRaises(RuntimeError):
                comp_obj.set_background(bg_img_path)

            # Populate cached alphas directly, verify no-bg passthrough then real background compositing
            comp_obj.width, comp_obj.height = 16, 16
            comp_obj.alphas = [alpha]
            raw_out, ms_no_bg = comp_obj.apply_to_frames([fg, fg])
            self.assertEqual(ms_no_bg, 0.0)
            self.assertTrue(np.all(raw_out[0] == 210))

            comp_obj.set_background(bg_img_path, blur_ksize=1)
            blended, ms_bg = comp_obj.apply_to_frames([fg, fg, fg])
            self.assertEqual(len(blended), 3)
            self.assertGreaterEqual(ms_bg, 0.0)
            self.assertTrue(np.all(blended[2][8:, :] <= 35))
            self.assertTrue(np.all(blended[2][:8, :] >= 170))

        # 3. WAV parser & ffmpeg encoding error handling (R1, R2)
        with self.assertRaises(ValueError):
            mod.parse_wav_duration_sec(b"not-a-wav")
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b"\x00\x00" * 3200)  # 0.2s
        valid_wav = buf.getvalue()
        self.assertAlmostEqual(mod.parse_wav_duration_sec(valid_wav), 0.2, places=3)

        with self.assertRaises(RuntimeError):
            mod.encode_frames_with_wav([fg], b"corrupt-audio-bytes", fps=25)

        # 4. Real WorkerHandler HTTP contracts: /health, /set_background (200/422), /render_chunk (200/422/500/truncated 400)
        def _real_render(wav_bytes: bytes):
            if wav_bytes == b"TRIGGER_500":
                raise RuntimeError("synthetic gpu failure")
            dur = mod.parse_wav_duration_sec(wav_bytes)
            n = max(1, int(round(dur * 25)))
            mp4 = mod.encode_frames_with_wav([fg] * n, wav_bytes, fps=25)
            return mp4, {"fps": 25.0, "elapsed_ms": 50.0, "engine": "passthrough_rvm_only", "lipsync_real": False}

        handler = mod.build_worker_handler(
            render_fn=_real_render,
            status_fn=lambda: {"status": "ok", "idle_frames": 1, "lipsync_real": False},
            set_bg_fn=comp_obj.set_background,
        )
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
                h = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(h["status"], "ok")
                self.assertFalse(h["lipsync_real"])

            # /render_chunk happy path with real ffmpeg encode
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/render_chunk",
                data=valid_wav,
                headers={"Content-Type": "audio/wav"},
                method="POST",
            )
            with opener.open(req, timeout=15) as resp:
                body = resp.read()
                self.assertIn(b"ftyp", body)
                self.assertEqual(resp.headers.get("X-Engine"), "passthrough_rvm_only")
                self.assertEqual(resp.headers.get("X-LipSync-Real"), "false")

            # /render_chunk invalid WAV -> 422
            bad_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/render_chunk",
                data=b"not-a-wav",
                headers={"Content-Type": "audio/wav"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx422:
                opener.open(bad_req, timeout=5)
            self.assertEqual(ctx422.exception.code, 422)

            # /render_chunk internal error -> 500
            err_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/render_chunk",
                data=b"TRIGGER_500",
                headers={"Content-Type": "audio/wav"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx500:
                opener.open(err_req, timeout=5)
            self.assertEqual(ctx500.exception.code, 500)

            # /set_background valid JPEG -> 200; invalid bytes -> 422
            ok_enc, jpg_buf = cv2.imencode(".jpg", bg)
            self.assertTrue(ok_enc)
            bg_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/set_background",
                data=jpg_buf.tobytes(),
                headers={"Content-Type": "image/jpeg"},
                method="POST",
            )
            with opener.open(bg_req, timeout=5) as resp:
                self.assertTrue(json.loads(resp.read().decode("utf-8"))["ok"])

            bad_bg_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/set_background",
                data=b"not-an-image",
                headers={"Content-Type": "image/jpeg"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx_bg:
                opener.open(bad_bg_req, timeout=5)
            self.assertEqual(ctx_bg.exception.code, 422)

            # Truncated body (Content-Length > actual bytes) -> 400 (R4)
            with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
                sock.sendall(
                    b"POST /render_chunk HTTP/1.1\r\n"
                    b"Host: 127.0.0.1\r\n"
                    b"Content-Length: 100\r\n"
                    b"Connection: close\r\n\r\n"
                    b"short"
                )
                sock.shutdown(socket.SHUT_WR)
                raw_resp = b""
                while True:
                    chunk = sock.recv(4096)
                    if not chunk:
                        break
                    raw_resp += chunk
                self.assertIn(b"400", raw_resp.splitlines()[0])
                self.assertIn(b"truncated_body", raw_resp)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
