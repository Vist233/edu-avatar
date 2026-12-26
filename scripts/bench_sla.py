#!/usr/bin/env python3
"""Real-artifact SLA benchmark for edu-avatar: measures ASR, LLM TTFT, First-Sentence TTFA, TTS, Barge-In, and QA hit rate."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edu_qa.tts import TinyZhTTSAdapter


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def levenshtein_chars(ref: str, hyp: str) -> int:
    r = [c for c in ref if "\u4e00" <= c <= "\u9fff" or c.isalnum()]
    h = [c for c in hyp if "\u4e00" <= c <= "\u9fff" or c.isalnum()]
    if not r:
        return len(h)
    dp = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        prev = dp[0]
        dp[0] = i
        for j, hc in enumerate(h, 1):
            cur = dp[j]
            cost = 0 if rc.lower() == hc.lower() else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[-1]


def char_error_rate(ref: str, hyp: str) -> float:
    r = [c for c in ref if "\u4e00" <= c <= "\u9fff" or c.isalnum()]
    if not r:
        return 0.0
    return round(levenshtein_chars(ref, hyp) / len(r), 4)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real HTTP SLA benchmark against edu_qa.server")
    parser.add_argument("--offline", action="store_true", help="Benchmark offline deterministic mode (no LLM network)")
    parser.add_argument("--out", default="", help="Optional path to write JSON benchmark report")
    args = parser.parse_args()

    port = pick_free_port()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    cmd = [sys.executable, "-m", "edu_qa.server", "--host", "127.0.0.1", "--port", str(port)]
    if args.offline:
        cmd.append("--offline")
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = f"http://127.0.0.1:{port}"

    try:
        health = None
        for _ in range(40):
            try:
                with opener.open(f"{base}/health", timeout=2) as r:
                    health = json.loads(r.read().decode("utf-8"))
                    break
            except Exception:
                time.sleep(0.15)
        assert health and health["status"] == "ok", f"Health failed: {health}"

        # 1. ASR Benchmark (3 realistic Chinese interview prompts synthesized via tiny-zh-tts, plus warmup)
        tts = TinyZhTTSAdapter()
        asr_samples = [
            "请介绍一下大模型中的注意力机制",
            "传统检索增强生成有哪些核心痛点",
            "实时交互数字人为什么必须支持随时打断",
        ]
        asr_results = []
        if health.get("asr_available") and tts.is_available():
            # One warmup call so ONNX session init is separated from steady-state latency
            warm_wav = tts.synthesize("你好测试").wav_bytes
            wreq = urllib.request.Request(
                f"{base}/v1/asr",
                data=warm_wav,
                headers={"Content-Type": "audio/wav", "X-Filename": "warm.wav"},
                method="POST",
            )
            with opener.open(wreq, timeout=20) as r:
                _ = r.read()

            for idx, text in enumerate(asr_samples):
                wav = tts.synthesize(text).wav_bytes
                payload_bytes = wav
                ctype = "audio/wav"
                fname = "q.wav"
                # Exercise real browser MediaRecorder WebM/Opus -> ffmpeg path on sample #2
                if idx == 1:
                    import tempfile

                    with tempfile.TemporaryDirectory() as tmpd:
                        w_in = Path(tmpd) / "in.wav"
                        w_out = Path(tmpd) / "in.webm"
                        w_in.write_bytes(wav)
                        r_enc = subprocess.run(
                            ["ffmpeg", "-y", "-i", str(w_in), "-c:a", "libopus", str(w_out)],
                            capture_output=True,
                        )
                        if r_enc.returncode == 0 and w_out.is_file():
                            payload_bytes = w_out.read_bytes()
                            ctype = "audio/webm"
                            fname = "mic.webm"
                t0 = time.perf_counter()
                req = urllib.request.Request(
                    f"{base}/v1/asr",
                    data=payload_bytes,
                    headers={"Content-Type": ctype, "X-Filename": fname},
                    method="POST",
                )
                with opener.open(req, timeout=15) as r:
                    out = json.loads(r.read().decode("utf-8"))
                http_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                cer = char_error_rate(text, out["text"])
                asr_results.append(
                    {
                        "ref": text,
                        "hyp": out["text"],
                        "format": fname,
                        "cer": cer,
                        "server_ms": out["elapsed_ms"],
                        "http_ms": http_ms,
                    }
                )

        # 2. True Streaming First-Sentence TTFA Benchmark (SSE first chunk -> /v1/tts first WAV byte)
        qa_queries = [
            ("什么是 MCP 协议？它和 Function Calling 有什么本质不同？", "agent-04"),
            ("Agent 和普通 ChatBot、Prompt Chain 的区别是什么？", "agent-01"),
            ("KV Cache 显存怎么算，PagedAttention 解决了什么？", "llm-02"),
        ]
        stream_runs = []
        matched_hits = 0
        for q, expected_id in qa_queries:
            t0 = time.perf_counter()
            req = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps(
                    {
                        "model": "edu-qa-short",
                        "stream": True,
                        "messages": [{"role": "user", "content": q}],
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            first_sentence = ""
            first_sentence_ms = None
            first_tts_ms = None
            ttfa_ms = None
            provider = "unknown"
            item_id = None
            total_chunks = 0

            with opener.open(req, timeout=30) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    chunk = json.loads(payload)
                    meta = chunk.get("edu_qa_meta")
                    if meta:
                        provider = meta.get("provider", provider)
                        item_id = meta.get("item_id", item_id)
                    delta = (chunk.get("choices") or [{}])[0].get("delta") or {}
                    content = delta.get("content")
                    if content:
                        total_chunks += 1
                        if first_sentence_ms is None:
                            first_sentence = content
                            first_sentence_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                            # Immediately synthesize first sentence via /v1/tts (mirrors frontend pipeline)
                            t_tts = time.perf_counter()
                            tts_req = urllib.request.Request(
                                f"{base}/v1/tts",
                                data=json.dumps({"text": first_sentence}).encode("utf-8"),
                                headers={"Content-Type": "application/json"},
                                method="POST",
                            )
                            with opener.open(tts_req, timeout=10) as tr:
                                wav_bytes = tr.read()
                            assert wav_bytes.startswith(b"RIFF")
                            first_tts_ms = round((time.perf_counter() - t_tts) * 1000.0, 1)
                            ttfa_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            if item_id == expected_id:
                matched_hits += 1
            stream_runs.append(
                {
                    "query": q,
                    "provider": provider,
                    "matched_expected": item_id == expected_id,
                    "first_sentence_chars": len(first_sentence),
                    "llm_first_sentence_ms": first_sentence_ms,
                    "tts_first_sentence_ms": first_tts_ms,
                    "ttfa_ms": ttfa_ms,
                    "full_stream_ms": total_ms,
                    "chunks": total_chunks,
                }
            )

        # 3. Barge-In Stream Abort Benchmark (close SSE connection immediately after first sentence)
        t_abort_req = time.perf_counter()
        abort_req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps(
                {
                    "model": "edu-qa-detailed",
                    "stream": True,
                    "messages": [{"role": "user", "content": "详细讲讲传统 RAG 痛点和 Advanced RAG 优化手段"}],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        barge_in_ms = None
        resp = opener.open(abort_req, timeout=30)
        try:
            for raw_line in resp:
                if b'"content"' in raw_line:
                    t_cancel = time.perf_counter()
                    resp.close()
                    barge_in_ms = round((time.perf_counter() - t_cancel) * 1000.0, 2)
                    break
        finally:
            try:
                resp.close()
            except Exception:
                pass
        # Confirm server stayed healthy after client abort AND can immediately serve an interrupting follow-up turn
        t_followup = time.perf_counter()
        follow_req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps(
                {
                    "model": "edu-qa-short",
                    "stream": True,
                    "messages": [{"role": "user", "content": "简短说说什么是 MCP 协议"}],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        followup_first_ms = None
        with opener.open(follow_req, timeout=30) as fresp:
            for raw_line in fresp:
                if b'"content"' in raw_line:
                    followup_first_ms = round((time.perf_counter() - t_followup) * 1000.0, 1)
                    break
        with opener.open(f"{base}/health", timeout=5) as r:
            post_health = json.loads(r.read().decode("utf-8"))
        assert post_health["status"] == "ok"

        avg_asr_ms = (
            round(sum(x["http_ms"] for x in asr_results) / len(asr_results), 1) if asr_results else None
        )
        avg_cer = (
            round(sum(x["cer"] for x in asr_results) / len(asr_results), 4) if asr_results else None
        )
        valid_ttfas = [x["ttfa_ms"] for x in stream_runs if x["ttfa_ms"] is not None]
        avg_ttfa_ms = round(sum(valid_ttfas) / len(valid_ttfas), 1) if len(valid_ttfas) == len(stream_runs) else None
        live_provider_ok = True if args.offline else all(r["provider"] != "offline" for r in stream_runs)
        sla_pass = {
            "asr_latency_le_500ms": (avg_asr_ms is not None and avg_asr_ms <= 500.0),
            "asr_cer_le_8pct": (avg_cer is not None and avg_cer <= 0.08),
            "ttfa_le_1200ms": (avg_ttfa_ms is not None and avg_ttfa_ms <= 1200.0),
            "live_provider_not_offline": live_provider_ok,
            "barge_in_le_300ms": (barge_in_ms is not None and barge_in_ms <= 300.0 and followup_first_ms is not None),
            "qa_hit_rate_100pct": (matched_hits == len(qa_queries)),
        }

        report = {
            "mode": "offline" if args.offline else "live",
            "asr_backend": health.get("asr_backend"),
            "asr_avg_http_ms": avg_asr_ms,
            "asr_avg_cer": avg_cer,
            "asr_samples": asr_results,
            "stream_avg_ttfa_ms": avg_ttfa_ms,
            "stream_runs": stream_runs,
            "barge_in_abort_ms": barge_in_ms,
            "barge_in_followup_first_chunk_ms": followup_first_ms,
            "qa_hit_rate": f"{matched_hits}/{len(qa_queries)}",
            "deepseek_spent_usd": post_health.get("deepseek_spent_usd", 0.0),
            "sla_checks": sla_pass,
            "all_sla_passed": all(sla_pass.values()),
        }
        out_str = json.dumps(report, ensure_ascii=False, indent=2)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(out_str + "\n", encoding="utf-8")
        print(out_str)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
