"""Length-controlled oral interview prompts, speech sanitizer, and sentence splitter."""

from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class LengthProfile:
    name: str
    target_chars_min: int
    target_chars_max: int
    max_tokens: int
    instruction: str


LENGTH_PROFILES: dict[str, LengthProfile] = {
    "short": LengthProfile(
        name="short",
        target_chars_min=70,
        target_chars_max=130,
        max_tokens=220,
        instruction="回答控制在 80 到 120 个汉字左右（约 25-35 秒口述）：直接给结论加 2-3 个最核心要点，不展开废话。",
    ),
    "medium": LengthProfile(
        name="medium",
        target_chars_min=160,
        target_chars_max=280,
        max_tokens=420,
        instruction="回答控制在 180 到 260 个汉字左右（约 50-70 秒口述）：先给一句总括结论，再分点讲清原理、关键取舍和 1 个工程落地细节。",
    ),
    "detailed": LengthProfile(
        name="detailed",
        target_chars_min=320,
        target_chars_max=520,
        max_tokens=760,
        instruction="回答控制在 350 到 500 个汉字左右（约 90-120 秒口述）：按大厂高分面试结构展开，依次说明核心定义、底层原理、工程痛点与解法，以及生产取舍或指标经验。",
    ),
}

DEFAULT_LENGTH = "medium"


def parse_length_directive(query: str, explicit_length: str | None = None) -> tuple[str, str]:
    """Extract optional inline length tag like [short], [medium], [detailed] or 简短/详细."""
    cleaned = query.strip()
    if explicit_length and explicit_length.lower() in LENGTH_PROFILES:
        return explicit_length.lower(), cleaned

    tag_match = re.match(r"^\[(short|medium|detailed)\]\s*", cleaned, flags=re.IGNORECASE)
    if tag_match:
        return tag_match.group(1).lower(), cleaned[tag_match.end():].strip()

    if any(tok in cleaned for tok in ("简短回答", "简单说说", "一句话", "简要回答", "30秒")):
        return "short", cleaned
    if any(tok in cleaned for tok in ("详细讲", "详细回答", "展开说说", "深入讲", "两分钟")):
        return "detailed", cleaned

    return DEFAULT_LENGTH, cleaned


def build_interview_messages(
    question: str,
    length: str = DEFAULT_LENGTH,
    reference_question: str | None = None,
    reference_points: tuple[str, ...] = (),
    reference_answer: str | None = None,
    include_follow_up: bool = False,
    follow_up: str | None = None,
) -> list[dict[str, str]]:
    profile = LENGTH_PROFILES.get(length, LENGTH_PROFILES[DEFAULT_LENGTH])

    system_lines = [
        "你是一位资深一线互联网大厂 AI 与后端技术面试辅导专家，同时作为实时语音数字人讲师回答用户提问。",
        "你的目标是给出直接、准确、结构清晰、可直接用于真实面试口述的高分回答。",
        f"篇幅硬要求：{profile.instruction}",
        "语音播报规范：",
        "1. 全程使用自然流畅的中文口语书面语，禁止输出 Markdown 标题符号（#）、加粗星号（**）、代码块、项目符号（-）或原始 LaTeX 公式。",
        "2. 需要分点时直接说「第一、第二、第三」，不要用符号列表。",
        "3. 不要说「这是一个好问题」「很高兴回答你」之类的客套话，第一句直接切入结论。",
        "4. 涉及技术事实必须准确，不编造不存在的指标或论文。",
    ]

    if reference_points or reference_answer:
        system_lines.append("")
        system_lines.append("【参考面试标准要点（必须准确覆盖，可用更自然的口语组织）】")
        if reference_question:
            system_lines.append(f"参考原题：{reference_question}")
        for idx, pt in enumerate(reference_points, 1):
            system_lines.append(f"要点{idx}：{pt}")
        if reference_answer:
            system_lines.append(f"参考标准口述：{reference_answer}")

    if include_follow_up and follow_up:
        system_lines.append(f"回答最后用一句自然的话引出这道追问：{follow_up}")

    return [
        {"role": "system", "content": "\n".join(system_lines)},
        {"role": "user", "content": question},
    ]


def build_feedback_messages(
    question: str,
    key_points: tuple[str, ...],
    learner_answer: str,
    follow_up: str = "",
) -> list[dict[str, str]]:
    points_text = "\n".join(f"{i}. {pt}" for i, pt in enumerate(key_points, 1))
    system_prompt = (
        "你是一位严格但建设性的大厂技术面试官，正在语音点评候选人的口头回答。\n"
        "请基于给定的考察要点，用简洁口语（120-200 字）给出：1) 肯定答对的核心点；2) 明确指出遗漏或讲偏的关键点；3) 给出可直接照着改进的面试表达建议。\n"
        "禁止使用 Markdown 符号和列表符号，适合直接语音播报。"
    )
    user_prompt = (
        f"面试原题：{question}\n"
        f"考察要点：\n{points_text}\n"
        f"候选人回答：{learner_answer}\n"
        + (f"可顺带抛出的追问：{follow_up}\n" if follow_up else "")
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def sanitize_for_speech(text: str) -> str:
    """Remove Markdown/LaTeX artifacts so TTS reads natural Chinese smoothly."""
    out = text.replace("\r\n", "\n")
    out = re.sub(r"```[\s\S]*?```", "", out)
    out = re.sub(r"`([^`]+)`", r"\1", out)
    out = re.sub(r"\*\*([^*]+)\*\*", r"\1", out)
    out = re.sub(r"\*([^*]+)\*", r"\1", out)
    out = re.sub(r"(?m)^\s*#{1,6}\s*", "", out)
    out = re.sub(r"(?m)^\s*[-*•]\s+", "", out)
    out = re.sub(r"\$\$([^$]+)\$\$", r"\1", out)
    out = re.sub(r"\$([^$]+)\$", r"\1", out)
    out = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", out)
    out = re.sub(r"\n{2,}", "\n", out)
    return out.strip()


def split_for_streaming(text: str) -> list[str]:
    """Split text into short Chinese/English sentences for low-latency TTS streaming."""
    cleaned = sanitize_for_speech(text)
    if not cleaned:
        return []
    parts = re.split(r"(?<=[。！？!?；;\n])", cleaned)
    chunks: list[str] = []
    for part in parts:
        seg = part.strip()
        if seg:
            chunks.append(seg)
    return chunks or [cleaned]
