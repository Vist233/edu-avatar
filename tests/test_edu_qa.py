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


if __name__ == "__main__":
    unittest.main()
