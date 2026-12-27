#!/usr/bin/env python3
"""Deterministic metrics and scoring helper for text-info-trainer (v2).

Reads a JSON payload from stdin (or --input file) and prints UTF-8 JSON results.
Model supplies qualitative judgments (point status, accuracy, structure,
redundancy deduction); this script handles counting, filler stats, voice duration
estimation, limit penalties, weighted coverage, and total score.

Payload fields:
  input_type: "text" | "voice"            (default: "text")
  summary_text: str                       (user's answer or voice transcript)
  audio_duration_sec: float | null        (actual voice duration if known)
  speech_rate_cpm: float                  (chars per minute for estimate, default 240)
  limit_mode: "word" | "char"             ("word"=Word-style字数 default; "char"=不含空格字符数)
  partial_ratio: float                    (credit ratio for partial points, default 0.5)
  reference_points: [
    {"point": str, "weight": number, "status": "full"|"partial"|"missed"}
  ]
  accuracy_score: number                  (0-20, rubric-guided)
  structure_score: number                 (0-15, rubric-guided)
  redundancy_deduction: number            (0-4, repetition/filler/off-topic detail)
"""

import json
import math
import re
import sys

MAX_TEXT_LIMIT = 300
MAX_VOICE_SEC = 60.0
DEFAULT_SPEECH_RATE_CPM = 240.0

# 常见中文口语填充词（仅作客观统计供模型参考，不机械自动扣分）
FILLER_PATTERNS = [
    r"就是说", r"对不对", r"是吧", r"对吧", r"好不好",
    r"嗯", r"啊", r"呃", r"那个", r"这个", r"就是", r"然后", r"其实",
]


def safe_float(value, default=0.0) -> float:
    if value is None or value == "":
        return float(default)
    try:
        f = float(value)
        if math.isnan(f) or math.isinf(f):
            return float(default)
        return f
    except (TypeError, ValueError):
        return float(default)


def count_words(text: str) -> int:
    """Word-style count (similar to Word 字数): CJK char = 1, Latin/digit token = 1."""
    text = text or ""
    cjk = re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff]", text)
    latin_words = re.findall(r"[A-Za-z0-9]+(?:[.'-][A-Za-z0-9]+)*", text)
    return len(cjk) + len(latin_words)


def speech_habit_stats(text: str) -> dict:
    text = text or ""
    filler_counts = {}
    total = 0
    for pat in FILLER_PATTERNS:
        hits = len(re.findall(pat, text))
        if hits:
            filler_counts[pat] = hits
            total += hits
    # 紧挨着重复的词组（如“数字数字”“无人机、无人机”）
    repeats = re.findall(r"([\u4e00-\u9fff]{1,4})[、，, ]?\1", text)
    top_fillers = sorted(filler_counts.items(), key=lambda kv: -kv[1])[:5]
    return {
        "filler_count": total,
        "top_fillers": [{"token": k, "count": v} for k, v in top_fillers],
        "adjacent_repeat_examples": repeats[:5],
        "note": "口头习惯客观统计，结合语境判断是否真冗余，不机械扣分",
    }


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def grade_for(total: float) -> str:
    if total >= 90:
        return "A（优秀）"
    if total >= 80:
        return "B（良好）"
    if total >= 70:
        return "C（合格）"
    return "D（需加强）"


def evaluate(payload: dict) -> dict:
    input_type = "voice" if payload.get("input_type") == "voice" else "text"
    text = payload.get("summary_text") or ""
    words = count_words(text)
    non_space_chars = len(re.sub(r"\s+", "", text))

    limit_mode = payload.get("limit_mode") if payload.get("limit_mode") in ("word", "char") else "word"
    limit_value = non_space_chars if limit_mode == "char" else words

    rate = safe_float(payload.get("speech_rate_cpm"), DEFAULT_SPEECH_RATE_CPM)
    if rate <= 0:
        rate = DEFAULT_SPEECH_RATE_CPM
    est_duration = round(words / rate * 60.0, 1)
    audio_dur = payload.get("audio_duration_sec")
    has_actual_duration = audio_dur is not None and str(audio_dur) != "" and safe_float(audio_dur, -1) >= 0
    duration = round(safe_float(audio_dur, est_duration), 1) if has_actual_duration else est_duration

    # Coverage (0-50)
    pts = payload.get("reference_points") or []
    partial_ratio = clamp(safe_float(payload.get("partial_ratio"), 0.5), 0.0, 1.0)
    ratio_map = {"full": 1.0, "partial": partial_ratio, "missed": 0.0}
    total_w = 0.0
    got_w = 0.0
    status_counts = {"full": 0, "partial": 0, "missed": 0}
    for p in pts:
        w = max(0.0, safe_float(p.get("weight"), 2))
        st = p.get("status", "missed")
        if st not in ratio_map:
            st = "missed"
        total_w += w
        got_w += w * ratio_map[st]
        status_counts[st] += 1
    coverage_score = round(50.0 * got_w / total_w, 1) if total_w > 0 else 0.0

    accuracy = round(clamp(safe_float(payload.get("accuracy_score")), 0, 20), 1)
    structure = round(clamp(safe_float(payload.get("structure_score")), 0, 15), 1)

    # Conciseness & limits (0-15)
    over_limit_units = max(0, limit_value - MAX_TEXT_LIMIT)
    over_sec = max(0.0, round(duration - MAX_VOICE_SEC, 1))
    pen_text = 0.0
    pen_time_full = 0.0
    pen_time = 0.0
    penalty_note = ""
    if input_type == "voice":
        if over_sec > 0:
            pen_time_full = min(8.0, round(over_sec * 0.15, 1))  # 每超10秒扣1.5分，上限8分
            if has_actual_duration:
                pen_time = pen_time_full
            else:
                # 估算时长存在语速误差：估算超时超过10秒宽免带才扣，且按50%折算
                over_after_grace = max(0.0, duration - (MAX_VOICE_SEC + 10.0))
                pen_time = round(min(8.0, round(over_after_grace * 0.15, 1)) * 0.5, 1)
                penalty_note = "估算时长含10秒宽免带并按50%折算超时扣分；提供实测秒数可按实际扣分"
                if pen_time == 0 and duration > MAX_VOICE_SEC:
                    penalty_note = "估算时长略超60秒但处于宽免范围内，本次不扣超时"
    else:
        pen_text = min(8.0, round(over_limit_units * 0.08, 1))  # 每超10单位扣0.8分，上限8分

    pen_redundancy = round(clamp(safe_float(payload.get("redundancy_deduction")), 0, 4), 1)
    conciseness = round(clamp(15.0 - pen_text - pen_time - pen_redundancy, 0, 15), 1)

    total = round(coverage_score + accuracy + structure + conciseness, 1)
    return {
        "input_type": input_type,
        "word_count": words,
        "non_space_char_count": non_space_chars,
        "limit_mode": limit_mode,
        "limit_value": limit_value,
        "text_limit": MAX_TEXT_LIMIT,
        "text_within_limit": limit_value <= MAX_TEXT_LIMIT,
        "duration_sec": duration,
        "duration_source": "audio_metadata" if has_actual_duration else "estimated",
        "estimated_duration_sec": est_duration,
        "speech_rate_cpm": rate,
        "voice_time_limit_sec": MAX_VOICE_SEC,
        "voice_within_limit": (duration <= MAX_VOICE_SEC) if input_type == "voice" else None,
        "scores": {
            "coverage_50": coverage_score,
            "accuracy_20": accuracy,
            "structure_15": structure,
            "conciseness_15": conciseness,
            "total_100": total,
        },
        "deductions": {
            "over_text_limit_units": over_limit_units if input_type == "text" else 0,
            "text_overlimit_penalty": pen_text,
            "over_voice_sec": over_sec if input_type == "voice" else 0.0,
            "voice_overtime_penalty": pen_time,
            "redundancy_penalty": pen_redundancy,
            "penalty_note": penalty_note,
        },
        "coverage_stats": {
            "point_count": len(pts),
            "full": status_counts["full"],
            "partial": status_counts["partial"],
            "missed": status_counts["missed"],
            "weighted_recall_pct": round(100.0 * got_w / total_w, 1) if total_w > 0 else 0.0,
        },
        "speech_habits": speech_habit_stats(text) if input_type == "voice" else None,
        "grade": grade_for(total),
        "total_rounded": int(math.floor(total + 0.5)),
    }


def main() -> None:
    for stream in (sys.stdin, sys.stdout):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    if args and args[0] == "--check-text":
        # 校验示范摘要是否同时满足 ≤300字 和估算语音 ≤60秒
        raw = sys.stdin.read()
        if raw.strip().startswith("{"):
            obj = json.loads(raw)
            text = obj.get("text", "")
            rate = safe_float(obj.get("speech_rate_cpm"), DEFAULT_SPEECH_RATE_CPM) or DEFAULT_SPEECH_RATE_CPM
        else:
            text = raw.strip()
            rate = DEFAULT_SPEECH_RATE_CPM
        w = count_words(text)
        sec = round(w / rate * 60.0, 1)
        print(json.dumps({
            "word_count": w,
            "non_space_char_count": len(re.sub(r"\s+", "", text)),
            "text_within_300": w <= MAX_TEXT_LIMIT,
            "estimated_voice_sec": sec,
            "voice_within_60_estimated": sec <= MAX_VOICE_SEC,
            "both_within_limits": (w <= MAX_TEXT_LIMIT and sec <= MAX_VOICE_SEC),
        }, ensure_ascii=False, indent=2))
    elif len(args) == 2 and args[0] == "--input":
        with open(args[1], "r", encoding="utf-8-sig") as f:
            payload = json.load(f)
        print(json.dumps(evaluate(payload), ensure_ascii=False, indent=2))
    else:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
        print(json.dumps(evaluate(payload), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
