"""Core interview/education Q&A engine with length control, nokey->DeepSeek fallback, and feedback."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import time
from typing import Iterable, Iterator

from .llm_client import FallbackLLMClient
from .prompts import (
    DEFAULT_LENGTH,
    LENGTH_PROFILES,
    build_feedback_messages,
    build_interview_messages,
    parse_length_directive,
    sanitize_for_speech,
    split_for_streaming,
)


@dataclass(frozen=True)
class InterviewItem:
    id: str
    topic: str
    question: str
    keywords: tuple[str, ...]
    standard_answer: str
    key_points: tuple[str, ...]
    follow_up: str
    company_tags: tuple[str, ...] = ()
    interviewer_intent: str = ""


@dataclass(frozen=True)
class QAResponse:
    matched: bool
    item_id: str | None
    topic: str | None
    answer: str
    length: str
    provider: str
    model: str
    key_points: tuple[str, ...] = ()
    follow_up: str | None = None
    confidence: float = 0.0
    estimated_cost_usd: float = 0.0
    mode: str = "interview_answer"


@dataclass(frozen=True)
class FeedbackResult:
    item_id: str
    score: float
    covered_points: tuple[str, ...]
    missing_points: tuple[str, ...]
    feedback_text: str
    provider: str = "offline"
    follow_up: str = ""


@dataclass(frozen=True)
class StreamSentenceChunk:
    text: str
    is_first: bool
    is_final: bool
    provider: str
    model: str
    matched: bool
    item_id: str | None
    topic: str | None
    length: str
    key_points: tuple[str, ...] = ()
    follow_up: str | None = None
    confidence: float = 0.0
    mode: str = "interview_answer"


def _normalize(text: str) -> str:
    return re.sub(r"\s+", "", text.lower())


def _extract_terms(text: str) -> set[str]:
    lowered = text.lower()
    ascii_terms = set(re.findall(r"[a-z0-9_-]{2,}", lowered))
    cjk_chars = re.findall(r"[\u4e00-\u9fff]", lowered)
    cjk_bigrams = {
        cjk_chars[i] + cjk_chars[i + 1]
        for i in range(len(cjk_chars) - 1)
    }
    return ascii_terms | cjk_bigrams


class EduQAEngine:
    """Direct, accurate, length-adjustable interview & education Q&A + feedback engine."""

    OUT_OF_SCOPE_REPLY = (
        "这个问题暂时不在当前课程标准知识库范围内。为了保证教学口径准确，"
        "我不会凭空猜测。你可以换个与当前课程相关的提问，或让我帮你记录给教研老师补充。"
    )

    def __init__(
        self,
        items: Iterable[InterviewItem],
        llm_client: FallbackLLMClient | None = None,
        min_match_confidence: float = 0.22,
        strict_kb: bool = False,
        log_path: str | Path | None = None,
    ) -> None:
        self.items: list[InterviewItem] = list(items)
        self.llm_client = llm_client or FallbackLLMClient(enable_remote=False)
        self.min_match_confidence = min_match_confidence
        self.strict_kb = strict_kb
        self.log_path = Path(log_path) if log_path else None
        self._idf = self._build_idf()

    @classmethod
    def from_json(
        cls,
        path: str | Path,
        llm_client: FallbackLLMClient | None = None,
        min_match_confidence: float = 0.22,
        strict_kb: bool = False,
        log_path: str | Path | None = None,
    ) -> "EduQAEngine":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        items = [
            InterviewItem(
                id=entry["id"],
                topic=entry["topic"],
                question=entry["question"],
                keywords=tuple(entry.get("keywords", ())),
                standard_answer=entry["standard_answer"],
                key_points=tuple(entry.get("key_points", ())),
                follow_up=entry.get("follow_up", ""),
                company_tags=tuple(entry.get("company_tags", ())),
                interviewer_intent=entry.get("interviewer_intent", ""),
            )
            for entry in raw
        ]
        return cls(
            items=items,
            llm_client=llm_client,
            min_match_confidence=min_match_confidence,
            strict_kb=strict_kb,
            log_path=log_path,
        )

    def _build_idf(self) -> dict[str, float]:
        doc_freq: dict[str, int] = {}
        total_docs = max(len(self.items), 1)
        for item in self.items:
            terms = _extract_terms(item.question + " " + " ".join(item.keywords) + " " + item.topic)
            for term in terms:
                doc_freq[term] = doc_freq.get(term, 0) + 1
        return {
            term: math.log((total_docs + 1.0) / (df + 1.0)) + 1.0
            for term, df in doc_freq.items()
        }

    def _score_item(self, query: str, item: InterviewItem) -> float:
        norm_query = _normalize(query)
        if not norm_query:
            return 0.0
        if norm_query == _normalize(item.question):
            return 1.0

        keyword_hits = sum(1 for kw in item.keywords if _normalize(kw) in norm_query)
        keyword_score = keyword_hits / max(len(item.keywords), 1)

        query_terms = _extract_terms(query)
        item_terms = _extract_terms(item.question + " " + " ".join(item.keywords) + " " + item.topic)
        if not query_terms:
            return round(keyword_score, 4)

        weighted_hit = sum(self._idf.get(t, 1.0) for t in (query_terms & item_terms))
        weighted_total = sum(self._idf.get(t, 1.0) for t in query_terms)
        overlap_score = weighted_hit / max(weighted_total, 1e-6)

        kw_boost = 0.25 if keyword_hits >= 2 else (0.12 if keyword_hits == 1 else 0.0)
        return min(1.0, round(0.50 * keyword_score + 0.50 * overlap_score + kw_boost, 4))

    def find_best_match(self, query: str) -> tuple[InterviewItem | None, float]:
        best_item: InterviewItem | None = None
        best_score = 0.0
        for item in self.items:
            score = self._score_item(query, item)
            if score > best_score:
                best_score = score
                best_item = item
        if best_item is None or best_score < self.min_match_confidence:
            return None, best_score
        return best_item, best_score

    def _format_offline_answer(
        self,
        item: InterviewItem,
        length: str,
        include_follow_up: bool,
    ) -> str:
        sentences = [s.strip() for s in re.split(r"(?<=[。！？])", item.standard_answer) if s.strip()]
        if length == "short":
            core = "".join(sentences[:2]) if len(sentences) >= 2 else item.standard_answer
            if len(core) > 135 and len(item.key_points) >= 2:
                core = f"核心要点有两点：第一，{item.key_points[0]}；第二，{item.key_points[1]}。"
            text = core
        elif length == "detailed":
            points_spoken = "；".join(
                f"第{idx}点，{pt}" for idx, pt in enumerate(item.key_points, 1)
            )
            intent_part = f"面试官问这道题，本质上是在考察：{item.interviewer_intent}" if item.interviewer_intent else ""
            text = f"{item.standard_answer} 总结一下面试必须答到的要点：{points_spoken}。{intent_part}".strip()
        else:
            text = item.standard_answer

        if include_follow_up and item.follow_up:
            text = f"{text} 顺便追问你一句：{item.follow_up}"
        return sanitize_for_speech(text)

    def _append_log(self, event: dict) -> None:
        if not self.log_path:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False) + "\n")

    def answer_question(
        self,
        query: str,
        length: str | None = None,
        include_follow_up: bool = False,
        strict_kb: bool | None = None,
    ) -> QAResponse:
        resolved_length, cleaned_query = parse_length_directive(query, explicit_length=length)
        profile = LENGTH_PROFILES.get(resolved_length, LENGTH_PROFILES[DEFAULT_LENGTH])
        use_strict = self.strict_kb if strict_kb is None else strict_kb

        matched_item, score = self.find_best_match(cleaned_query)

        if use_strict and matched_item is None:
            resp = QAResponse(
                matched=False,
                item_id=None,
                topic=None,
                answer=self.OUT_OF_SCOPE_REPLY,
                length=resolved_length,
                provider="offline",
                model="deterministic-kb",
                confidence=score,
                mode="refusal",
            )
            self._append_log({"ts": time.time(), "type": "qa", "query": cleaned_query, "mode": "refusal"})
            return resp

        messages = build_interview_messages(
            question=cleaned_query,
            length=resolved_length,
            reference_question=matched_item.question if matched_item else None,
            reference_points=matched_item.key_points if matched_item else (),
            reference_answer=matched_item.standard_answer if matched_item else None,
            include_follow_up=include_follow_up,
            follow_up=matched_item.follow_up if matched_item else None,
        )
        llm_res = self.llm_client.chat(messages=messages, max_tokens=profile.max_tokens, temperature=0.25)

        if llm_res is not None:
            spoken = sanitize_for_speech(llm_res.text)
            resp = QAResponse(
                matched=matched_item is not None,
                item_id=matched_item.id if matched_item else None,
                topic=matched_item.topic if matched_item else "通用技术问答",
                answer=spoken,
                length=resolved_length,
                provider=llm_res.provider,
                model=llm_res.model,
                key_points=matched_item.key_points if matched_item else (),
                follow_up=matched_item.follow_up if matched_item else None,
                confidence=score,
                estimated_cost_usd=llm_res.estimated_cost_usd,
                mode="interview_answer",
            )
        elif matched_item is not None:
            spoken = self._format_offline_answer(matched_item, resolved_length, include_follow_up)
            resp = QAResponse(
                matched=True,
                item_id=matched_item.id,
                topic=matched_item.topic,
                answer=spoken,
                length=resolved_length,
                provider="offline",
                model="deterministic-kb",
                key_points=matched_item.key_points,
                follow_up=matched_item.follow_up or None,
                confidence=score,
                mode="standard_answer",
            )
        else:
            resp = QAResponse(
                matched=False,
                item_id=None,
                topic=None,
                answer=self.OUT_OF_SCOPE_REPLY,
                length=resolved_length,
                provider="offline",
                model="deterministic-kb",
                confidence=score,
                mode="refusal",
            )

        self._append_log(
            {
                "ts": time.time(),
                "type": "qa",
                "query": cleaned_query,
                "item_id": resp.item_id,
                "length": resp.length,
                "provider": resp.provider,
                "model": resp.model,
                "cost_usd": resp.estimated_cost_usd,
                "chars": len(resp.answer),
            }
        )
        return resp

    def answer_question_stream(
        self,
        query: str,
        length: str | None = None,
        include_follow_up: bool = False,
        strict_kb: bool | None = None,
    ) -> Iterator[StreamSentenceChunk]:
        """Yields sanitized Chinese sentences as soon as the first sentence boundary arrives."""
        resolved_length, cleaned_query = parse_length_directive(query, explicit_length=length)
        profile = LENGTH_PROFILES.get(resolved_length, LENGTH_PROFILES[DEFAULT_LENGTH])
        use_strict = self.strict_kb if strict_kb is None else strict_kb

        matched_item, score = self.find_best_match(cleaned_query)

        def _make_chunk(
            text: str,
            *,
            is_first: bool,
            is_final: bool,
            provider: str,
            model: str,
            mode: str,
        ) -> StreamSentenceChunk:
            return StreamSentenceChunk(
                text=text,
                is_first=is_first,
                is_final=is_final,
                provider=provider,
                model=model,
                matched=matched_item is not None,
                item_id=matched_item.id if matched_item else None,
                topic=matched_item.topic if matched_item else ("通用技术问答" if mode != "refusal" else None),
                length=resolved_length,
                key_points=matched_item.key_points if matched_item else (),
                follow_up=matched_item.follow_up if matched_item else None,
                confidence=score,
                mode=mode,
            )

        if use_strict and matched_item is None:
            self._append_log({"ts": time.time(), "type": "qa_stream", "query": cleaned_query, "mode": "refusal"})
            yield _make_chunk(
                self.OUT_OF_SCOPE_REPLY,
                is_first=True,
                is_final=True,
                provider="offline",
                model="deterministic-kb",
                mode="refusal",
            )
            return

        messages = build_interview_messages(
            question=cleaned_query,
            length=resolved_length,
            reference_question=matched_item.question if matched_item else None,
            reference_points=matched_item.key_points if matched_item else (),
            reference_answer=matched_item.standard_answer if matched_item else None,
            include_follow_up=include_follow_up,
            follow_up=matched_item.follow_up if matched_item else None,
        )
        stream_pack = self.llm_client.chat_stream(
            messages=messages,
            max_tokens=profile.max_tokens,
            temperature=0.25,
        )

        if stream_pack is None:
            if matched_item is not None:
                full = self._format_offline_answer(matched_item, resolved_length, include_follow_up)
                mode = "standard_answer"
            else:
                full = self.OUT_OF_SCOPE_REPLY
                mode = "refusal"
            segs = split_for_streaming(full)
            for idx, seg in enumerate(segs):
                yield _make_chunk(
                    seg,
                    is_first=(idx == 0),
                    is_final=(idx == len(segs) - 1),
                    provider="offline",
                    model="deterministic-kb",
                    mode=mode,
                )
            self._append_log(
                {
                    "ts": time.time(),
                    "type": "qa_stream",
                    "query": cleaned_query,
                    "item_id": matched_item.id if matched_item else None,
                    "length": resolved_length,
                    "provider": "offline",
                    "chars": len(full),
                }
            )
            return

        provider, model, delta_iter = stream_pack
        buf = ""
        sent_count = 0
        total_chars = 0
        sentence_end_re = re.compile(r"(?<=[。！？!?；;\n])")
        soft_clause_re = re.compile(r"(?<=[，,、：:])")

        try:
            for delta in delta_iter:
                buf += delta
                # Flush complete sentences immediately as soon as sentence-end punctuation appears
                while True:
                    parts = sentence_end_re.split(buf)
                    if len(parts) > 1:
                        ready_raw = parts[0]
                        buf = "".join(parts[1:])
                        ready = sanitize_for_speech(ready_raw)
                        if ready:
                            total_chars += len(ready)
                            yield _make_chunk(
                                ready,
                                is_first=(sent_count == 0),
                                is_final=False,
                                provider=provider,
                                model=model,
                                mode="interview_answer",
                            )
                            sent_count += 1
                        continue
                    # For the very first chunk only, if LLM writes a long opening clause (>36 chars),
                    # flush at the first comma so TTS can start speaking within SLA.
                    if sent_count == 0 and len(buf) >= 36:
                        cparts = soft_clause_re.split(buf, maxsplit=1)
                        if len(cparts) > 1 and len(cparts[0].strip()) >= 12:
                            ready = sanitize_for_speech(cparts[0])
                            buf = cparts[1]
                            if ready:
                                total_chars += len(ready)
                                yield _make_chunk(
                                    ready,
                                    is_first=True,
                                    is_final=False,
                                    provider=provider,
                                    model=model,
                                    mode="interview_answer",
                                )
                                sent_count += 1
                                continue
                    break

            tail = sanitize_for_speech(buf)
            if tail:
                total_chars += len(tail)
                yield _make_chunk(
                    tail,
                    is_first=(sent_count == 0),
                    is_final=True,
                    provider=provider,
                    model=model,
                    mode="interview_answer",
                )
                sent_count += 1
        finally:
            close_fn = getattr(delta_iter, "close", None)
            if callable(close_fn):
                close_fn()
            self._append_log(
                {
                    "ts": time.time(),
                    "type": "qa_stream",
                    "query": cleaned_query,
                    "item_id": matched_item.id if matched_item else None,
                    "length": resolved_length,
                    "provider": provider,
                    "model": model,
                    "chars": total_chars,
                    "chunks": sent_count,
                }
            )

    def evaluate_learner_answer(self, item_id: str, learner_answer: str) -> FeedbackResult:
        target = next((it for it in self.items if it.id == item_id), None)
        if target is None:
            raise KeyError(f"Unknown interview item_id: {item_id}")

        learner_terms = _extract_terms(learner_answer)
        covered: list[str] = []
        missing: list[str] = []

        for point in target.key_points:
            point_terms = _extract_terms(point)
            overlap_ratio = len(learner_terms & point_terms) / max(len(point_terms), 1)
            if overlap_ratio >= 0.22:
                covered.append(point)
            else:
                missing.append(point)

        score = round(len(covered) / max(len(target.key_points), 1), 2)

        llm_res = self.llm_client.chat(
            messages=build_feedback_messages(
                question=target.question,
                key_points=target.key_points,
                learner_answer=learner_answer,
                follow_up=target.follow_up,
            ),
            max_tokens=320,
            temperature=0.25,
        )

        if llm_res is not None:
            feedback_text = sanitize_for_speech(llm_res.text)
            provider = llm_res.provider
        else:
            provider = "offline"
            if not missing:
                feedback_text = (
                    f"回答非常完整，{len(target.key_points)} 个核心考察点全部覆盖到了。"
                    f"面试时可以顺着这道追问继续准备：{target.follow_up}"
                )
            elif covered:
                feedback_text = (
                    f"你答对了 {len(covered)}/{len(target.key_points)} 个核心要点，"
                    f"建议补充以下遗漏点：{'；'.join(missing)}。"
                )
            else:
                feedback_text = (
                    f"目前还没有命中面试官的核心考察点，建议围绕以下要点重构回答：{'；'.join(missing)}。"
                )

        result = FeedbackResult(
            item_id=target.id,
            score=score,
            covered_points=tuple(covered),
            missing_points=tuple(missing),
            feedback_text=feedback_text,
            provider=provider,
            follow_up=target.follow_up,
        )
        self._append_log(
            {
                "ts": time.time(),
                "type": "feedback",
                "item_id": target.id,
                "score": score,
                "provider": provider,
            }
        )
        return result
