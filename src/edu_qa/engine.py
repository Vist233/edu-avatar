"""Core standard Q&A retrieval, grounding, and structured feedback engine."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Iterable


@dataclass(frozen=True)
class CurriculumItem:
    id: str
    topic: str
    question: str
    keywords: tuple[str, ...]
    standard_answer: str
    key_points: tuple[str, ...]
    follow_up: str


@dataclass(frozen=True)
class QAResponse:
    matched: bool
    item_id: str | None
    topic: str | None
    answer: str
    key_points: tuple[str, ...] = ()
    follow_up: str | None = None
    confidence: float = 0.0
    mode: str = "standard_answer"


@dataclass(frozen=True)
class FeedbackResult:
    item_id: str
    score: float
    covered_points: tuple[str, ...]
    missing_points: tuple[str, ...]
    feedback_text: str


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
    """Deterministic standard Q&A + feedback engine with strict out-of-scope refusal."""

    OUT_OF_SCOPE_REPLY = (
        "这个问题暂时不在当前课程标准知识库范围内。为了保证教学口径准确，"
        "我不会凭空猜测。你可以换个与当前课程相关的提问，或让我帮你记录给教研老师补充。"
    )

    def __init__(self, items: Iterable[CurriculumItem], min_confidence: float = 0.25) -> None:
        self.items: list[CurriculumItem] = list(items)
        self.min_confidence = min_confidence

    @classmethod
    def from_json(cls, path: str | Path, min_confidence: float = 0.25) -> "EduQAEngine":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        items = [
            CurriculumItem(
                id=entry["id"],
                topic=entry["topic"],
                question=entry["question"],
                keywords=tuple(entry.get("keywords", ())),
                standard_answer=entry["standard_answer"],
                key_points=tuple(entry.get("key_points", ())),
                follow_up=entry.get("follow_up", ""),
            )
            for entry in raw
        ]
        return cls(items=items, min_confidence=min_confidence)

    def _score_item(self, query: str, item: CurriculumItem) -> float:
        norm_query = _normalize(query)
        if not norm_query:
            return 0.0

        # Exact or near-exact match on canonical question
        if norm_query == _normalize(item.question):
            return 1.0

        keyword_hits = sum(1 for kw in item.keywords if _normalize(kw) in norm_query)
        keyword_score = keyword_hits / max(len(item.keywords), 1)

        query_terms = _extract_terms(query)
        item_terms = _extract_terms(item.question + " " + " ".join(item.keywords))
        overlap = len(query_terms & item_terms) / max(len(query_terms), 1)

        return min(1.0, round(0.65 * keyword_score + 0.35 * overlap, 4))

    def answer_question(self, query: str, include_follow_up: bool = True) -> QAResponse:
        best_item: CurriculumItem | None = None
        best_score = 0.0

        for item in self.items:
            score = self._score_item(query, item)
            if score > best_score:
                best_score = score
                best_item = item

        if best_item is None or best_score < self.min_confidence:
            return QAResponse(
                matched=False,
                item_id=None,
                topic=None,
                answer=self.OUT_OF_SCOPE_REPLY,
                confidence=best_score,
                mode="refusal",
            )

        spoken_answer = best_item.standard_answer
        if include_follow_up and best_item.follow_up:
            spoken_answer = f"{spoken_answer}\n\n互动确认：{best_item.follow_up}"

        return QAResponse(
            matched=True,
            item_id=best_item.id,
            topic=best_item.topic,
            answer=spoken_answer,
            key_points=best_item.key_points,
            follow_up=best_item.follow_up or None,
            confidence=best_score,
            mode="standard_answer",
        )

    def evaluate_learner_answer(self, item_id: str, learner_answer: str) -> FeedbackResult:
        target = next((it for it in self.items if it.id == item_id), None)
        if target is None:
            raise KeyError(f"Unknown curriculum item_id: {item_id}")

        learner_terms = _extract_terms(learner_answer)
        covered: list[str] = []
        missing: list[str] = []

        for point in target.key_points:
            point_terms = _extract_terms(point)
            overlap_ratio = len(learner_terms & point_terms) / max(len(point_terms), 1)
            if overlap_ratio >= 0.25:
                covered.append(point)
            else:
                missing.append(point)

        score = round(len(covered) / max(len(target.key_points), 1), 2)
        if not missing:
            feedback_text = "回答完整，核心要点都覆盖到了。"
        elif covered:
            feedback_text = (
                f"你答对了部分要点（{len(covered)}/{len(target.key_points)}），"
                f"还可以补充：{'；'.join(missing)}。"
            )
        else:
            feedback_text = (
                f"目前还没有命中核心要点，建议重点掌握：{'；'.join(missing)}。"
            )

        return FeedbackResult(
            item_id=target.id,
            score=score,
            covered_points=tuple(covered),
            missing_points=tuple(missing),
            feedback_text=feedback_text,
        )
