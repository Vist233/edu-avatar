import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edu_qa.engine import EduQAEngine


class TestEduQAEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = EduQAEngine.from_json(ROOT / "data" / "sample_curriculum.json")

    def test_matches_standard_rag_question(self) -> None:
        res = self.engine.answer_question("企业培训问答系统为什么要使用 RAG？")
        self.assertTrue(res.matched)
        self.assertEqual(res.item_id, "ai-rag-001")
        self.assertIn("检索增强生成", res.answer)
        self.assertEqual(res.mode, "standard_answer")

    def test_refuses_out_of_scope_question(self) -> None:
        res = self.engine.answer_question("明天北京天气怎么样？")
        self.assertFalse(res.matched)
        self.assertIsNone(res.item_id)
        self.assertEqual(res.mode, "refusal")
        self.assertIn("不在当前课程标准知识库范围内", res.answer)

    def test_evaluates_learner_feedback(self) -> None:
        fb = self.engine.evaluate_learner_answer(
            "ai-rag-001",
            "RAG 是先检索外部权威知识库再生成回答，可以降低大模型幻觉并保证标准口径一致。",
        )
        self.assertGreaterEqual(fb.score, 0.66)
        self.assertEqual(len(fb.covered_points), 2)
        self.assertEqual(len(fb.missing_points), 1)


if __name__ == "__main__":
    unittest.main()
