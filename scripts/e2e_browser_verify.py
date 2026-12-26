#!/usr/bin/env python3
"""Headless Playwright real-browser E2E verifier for edu-avatar Step 3 UI (1440x900 desktop & 390x844 mobile)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "artifacts" / "ui_verify"


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    port = pick_free_port()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    with tempfile.TemporaryDirectory() as tmp_uploads:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "edu_qa.server",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--uploads-dir",
                tmp_uploads,
                "--offline",
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        _run_browser_checks(port, proc)


def _run_browser_checks(port: int, proc: subprocess.Popen) -> None:
    base = f"http://127.0.0.1:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    try:
        for _ in range(40):
            if proc.poll() is not None:
                raise RuntimeError(f"Server exited early: {proc.stderr.read() if proc.stderr else ''}")
            try:
                with opener.open(f"{base}/health", timeout=2) as r:
                    if json.loads(r.read().decode("utf-8")).get("status") == "ok":
                        break
            except Exception:
                time.sleep(0.15)
        else:
            raise RuntimeError(f"Server failed to become healthy on port {port}")

        console_errors: list[str] = []
        page_errors: list[str] = []
        failed_responses: list[str] = []

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            try:
                # 1. Desktop 1440x900 full-flow verification
                ctx = browser.new_context(viewport={"width": 1440, "height": 900})
                page = ctx.new_page()
                page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
                page.on("pageerror", lambda err: page_errors.append(str(err)))
                page.on(
                    "response",
                    lambda r: failed_responses.append(f"{r.status} {r.url}") if r.status >= 400 else None,
                )

                page.goto(base, wait_until="networkidle")
                page.wait_for_timeout(350)

                # Verify zero horizontal overflow & stage dominance
                metrics = page.evaluate(
                    """() => {
                    const img = document.getElementById('interviewerImg');
                    const stage = document.getElementById('videoStage').getBoundingClientRect();
                    return {
                        scrollW: document.documentElement.scrollWidth,
                        innerW: window.innerWidth,
                        stageAreaRatio: (stage.width * stage.height) / (window.innerWidth * window.innerHeight),
                        imgNaturalW: img ? img.naturalWidth : 0,
                        hasCanvas: !!document.querySelector('canvas'),
                        drawerCollapsed: document.getElementById('studioDrawer').classList.contains('collapsed')
                    };
                }"""
                )
                assert metrics["scrollW"] <= metrics["innerW"], f"Desktop overflow: {metrics}"
                assert metrics["stageAreaRatio"] >= 0.65, f"Stage too small: {metrics}"
                assert metrics["imgNaturalW"] > 0, f"Real human image did not load: {metrics}"
                assert not metrics["hasCanvas"], "Unexpected 2D canvas found"
                assert metrics["drawerCollapsed"], "Drawer should be collapsed by default"

                desktop_stage_png = OUT_DIR / "desktop_stage.png"
                page.screenshot(path=str(desktop_stage_png))

                # Open drawer, select 30s pill, ask question via input + Enter
                page.click("#drawerToggleBtn")
                page.wait_for_timeout(250)
                page.click('.length-seg button[data-len="short"]')
                page.fill("#questionInput", "什么是 MCP 协议？它和 Function Calling 有什么本质不同？")
                page.press("#questionInput", "Enter")
                page.wait_for_function(
                    "() => document.getElementById('answerBox').textContent.length > 30",
                    timeout=10000,
                )
                page.wait_for_timeout(250)
                answer_text = page.text_content("#answerBox") or ""
                points_count = page.locator("#pointsList li").count()
                assert "MCP" in answer_text and points_count >= 2, f"QA failed: {answer_text}"

                desktop_drawer_png = OUT_DIR / "desktop_drawer.png"
                page.screenshot(path=str(desktop_drawer_png))

                # Barge-in check: click stopBtn if speaking, or trigger new question + interrupt immediately
                page.fill("#questionInput", "ReAct 框架落地有哪些痛点？")
                page.press("#questionInput", "Enter")
                page.wait_for_timeout(120)
                if not page.locator("#stopBtn").evaluate("el => el.classList.contains('hidden')"):
                    page.click("#stopBtn")
                    page.wait_for_timeout(150)
                    assert page.locator("#stopBtn").evaluate("el => el.classList.contains('hidden')")

                # Uncheck autoSpeakCheck -> ask -> verify UI cleanly returns to idle (R4 regression check)
                page.click('.drawer-tab[data-tab="studio"]')
                page.uncheck("#autoSpeakCheck")
                page.click('.drawer-tab[data-tab="qa"]')
                page.fill("#questionInput", "KV Cache 显存怎么算？")
                page.press("#questionInput", "Enter")
                page.wait_for_function(
                    "() => document.getElementById('stopBtn').classList.contains('hidden') && document.getElementById('answerBox').textContent.includes('KV')",
                    timeout=10000,
                )

                # Test Mock Interview Feedback tab (with autoSpeak off -> returns to idle cleanly)
                page.click('.drawer-tab[data-tab="feedback"]')
                page.fill(
                    "#learnerAnswerInput",
                    "ChatBot 是开环文本生成，Agent 是闭环决策系统，可以根据工具返回结果动态调整下一步动作。",
                )
                page.click("#feedbackBtn")
                page.wait_for_function(
                    "() => document.getElementById('feedbackBox').textContent.includes('要点覆盖得分') && document.getElementById('stopBtn').classList.contains('hidden')",
                    timeout=10000,
                )

                # Test Self-Hosted Avatar Onboarding upload on Studio tab
                page.click('.drawer-tab[data-tab="studio"]')
                src_photo = ROOT / "assets" / "real_interviewer.jpg"
                assert src_photo.is_file(), f"Missing required test fixture: {src_photo}"
                page.set_input_files("#avatarFileInput", str(src_photo))
                page.wait_for_function(
                    "() => !document.getElementById('interviewerVideo').classList.contains('hidden')",
                    timeout=15000,
                )
                ctx.close()

                # 2. Mobile 390x844 responsive + drawer + QA check
                mctx = browser.new_context(viewport={"width": 390, "height": 844})
                mpage = mctx.new_page()
                mpage.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
                mpage.on("pageerror", lambda err: page_errors.append(str(err)))
                mpage.on(
                    "response",
                    lambda r: failed_responses.append(f"{r.status} {r.url}") if r.status >= 400 else None,
                )
                mpage.goto(base, wait_until="networkidle")
                mpage.wait_for_timeout(350)
                m_metrics = mpage.evaluate(
                    """() => ({
                        scrollW: document.documentElement.scrollWidth,
                        innerW: window.innerWidth,
                        dockRect: document.querySelector('.call-dock').getBoundingClientRect().toJSON()
                    })"""
                )
                assert m_metrics["scrollW"] <= m_metrics["innerW"], f"Mobile overflow: {m_metrics}"
                assert m_metrics["dockRect"]["left"] >= 0 and m_metrics["dockRect"]["right"] <= 390
                assert m_metrics["dockRect"]["bottom"] <= 844
                mobile_stage_png = OUT_DIR / "mobile_stage.png"
                mpage.screenshot(path=str(mobile_stage_png))

                # Open and close mobile drawer cleanly
                mpage.click("#drawerToggleBtn")
                mpage.wait_for_timeout(250)
                assert not mpage.locator("#studioDrawer").evaluate("el => el.classList.contains('collapsed')")
                mpage.click("#drawerCloseBtn")
                mpage.wait_for_timeout(250)
                assert mpage.locator("#studioDrawer").evaluate("el => el.classList.contains('collapsed')")
                mctx.close()
            finally:
                browser.close()

        assert not page_errors, f"Uncaught page errors: {page_errors}"
        assert not failed_responses, f"Unexpected HTTP >=400 responses: {failed_responses}"
        assert not console_errors, f"Unexpected console errors: {console_errors}"
        print(
            json.dumps(
                {
                    "browser_e2e": "PASS",
                    "desktop_metrics": metrics,
                    "mobile_metrics": m_metrics,
                    "qa_points_rendered": points_count,
                    "console_errors": console_errors,
                    "failed_responses": failed_responses,
                    "screenshots": [
                        str(desktop_stage_png),
                        str(desktop_drawer_png),
                        str(mobile_stage_png),
                    ],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
