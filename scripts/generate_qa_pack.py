#!/usr/bin/env python3
"""Generate interview Q&A answers (nokey -> DeepSeek fallback) and 24 kHz tiny-zh-tts WAVs for real-human lip-sync."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edu_qa.engine import EduQAEngine
from edu_qa.llm_client import FallbackLLMClient
from edu_qa.tts import TinyZhTTSAdapter


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Q&A text + tiny-zh-tts WAV pack for MuseTalk lip-sync")
    parser.add_argument("--out-dir", default=str(ROOT / "artifacts" / "qa_pack"))
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--length", default="short", choices=["short", "medium", "detailed"])
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--max-budget-usd", type=float, default=1.0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    llm_client = FallbackLLMClient(max_budget_usd=args.max_budget_usd, enable_remote=not args.offline)
    engine = EduQAEngine.from_json(ROOT / "data" / "interview_bank.json", llm_client=llm_client)
    tts = TinyZhTTSAdapter()

    results = []
    for item in engine.items[: args.count]:
        qa = engine.answer_question(item.question, length=args.length, include_follow_up=False)
        wav_path = audio_dir / f"{item.id}_{args.length}.wav"
        tts_res = tts.synthesize_to_file(qa.answer, wav_path)

        sample_learner = (
            f"我觉得核心是{item.key_points[0]}，另外还涉及{item.key_points[1]}。"
            if len(item.key_points) >= 2
            else item.key_points[0]
        )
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
                "audio_duration_sec": tts_res.duration_sec,
                "tts_elapsed_sec": tts_res.elapsed_sec,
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
            f"audio={tts_res.duration_sec:.2f}s (tts={tts_res.elapsed_sec*1000:.1f}ms) -> {wav_path.name}"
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
