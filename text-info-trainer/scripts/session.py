#!/usr/bin/env python3
"""Session state manager for text-info-trainer (v2).

All commands take optional --state <path> (default: .text-info-trainer/session.json
under current working directory). JSON payloads are read from stdin.

Subcommands:
  init         Initialize session file (optional stdin: {"speech_rate_cpm":240, ...})
  status       Show compact state. Add --show-points to include full reference points (for context recovery).
  new-round    stdin: {source_title, source_text?, source_word_count?, source_file?, difficulty?, genre?, reference_points:[...], scoring_note?}
  retry        Re-practice current round. Keeps points, tracks attempt count, auto-marks open_book once exposed.
  view-answers Mark current round as closed with answers viewed (open_book=True, not scored).
  record       stdin: {input_type, summary_text, audio_duration_sec?, speech_rate_cpm?, limit_mode?,
                       point_statuses:["full"|"partial"|"missed", ...], accuracy_score, structure_score,
                       redundancy_deduction, weak_spots?:[...], note?:str}
  summary      Aggregate closed-book vs open-book scores, dimension averages, weak-spot frequency.
"""

import argparse
import json
import os
import sys
import time
from collections import Counter

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from evaluate_metrics import count_words, evaluate  # noqa: E402

DEFAULT_STATE_PATH = os.path.join(".text-info-trainer", "session.json")
DEFAULT_CONFIG = {"speech_rate_cpm": 240.0, "genre": "综合", "difficulty": "标准", "limit_mode": "word"}


def default_session() -> dict:
    return {
        "schema_version": 2,
        "round": 0,
        "round_seq": 0,
        "status": "idle",
        "open_book": False,
        "config": dict(DEFAULT_CONFIG),
        "reference_points": [],
        "attempts": [],
        "history": [],
    }


def read_json_stdin() -> dict:
    raw = sys.stdin.read()
    if not raw.strip():
        return {}
    return json.loads(raw)


def load_session(path: str) -> dict:
    if not os.path.exists(path):
        return default_session()
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("session root must be an object")
    except (json.JSONDecodeError, ValueError) as exc:
        backup = path + ".corrupt-" + time.strftime("%Y%m%d%H%M%S")
        os.replace(path, backup)
        data = default_session()
        data["recovered_from_corrupt"] = os.path.basename(backup)
        data["corrupt_error"] = str(exc)
    # 兼容 v1 历史记录（无 event/scores 字段的旧格式），不丢既往成绩
    raw_history = data.get("history") or []
    norm_history = []
    for h in raw_history:
        if not isinstance(h, dict):
            continue
        if "event" not in h:
            h = dict(h)
            mode = str(h.get("mode", ""))
            if "total" in h and isinstance(h.get("total"), (int, float)):
                h["event"] = "attempt"
                h.setdefault("open_book", False)
                h.setdefault("scores", {})
                h.setdefault("input_type", "voice" if "语音" in mode else "text")
                h.setdefault("weak_spots", [])
            else:
                h["event"] = "view_answers"
                h.setdefault("open_book", True)
        h.setdefault("round_seq", h.get("round", 0))
        norm_history.append(h)
    data["history"] = norm_history
    data["schema_version"] = 2
    data.setdefault("attempts", [])
    data.setdefault("reference_points", [])
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(data.get("config") or {})
    data["config"] = cfg
    data.setdefault("round", 0)
    data.setdefault("round_seq", data.get("round", 0))
    data.setdefault("status", "idle")
    data.setdefault("open_book", False)
    return data


def save_session(path: str, data: dict) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def compact_status(data: dict, show_points: bool = False) -> dict:
    out = {
        "round": data.get("round"),
        "round_seq": data.get("round_seq"),
        "status": data.get("status"),
        "open_book": data.get("open_book"),
        "source_title": data.get("source_title"),
        "source_word_count": data.get("source_word_count"),
        "source_file": data.get("source_file"),
        "difficulty": data.get("difficulty"),
        "genre": data.get("genre"),
        "point_count": len(data.get("reference_points") or []),
        "total_weight": sum(p.get("weight", 0) for p in (data.get("reference_points") or [])),
        "attempts_in_round": len(data.get("attempts") or []),
        "config": data.get("config"),
        "scored_history_count": sum(1 for h in data.get("history", []) if h.get("event") == "attempt"),
    }
    if show_points:
        out["reference_points"] = data.get("reference_points")
        out["scoring_note"] = data.get("scoring_note")
    return out


def build_summary(data: dict) -> dict:
    scored = [h for h in data.get("history", []) if h.get("event") == "attempt"]
    closed = [h for h in scored if not h.get("open_book")]
    opened = [h for h in scored if h.get("open_book")]

    def block(items):
        if not items:
            return {"count": 0}
        totals = [h["total"] for h in items]
        avg_first = sum(totals[:3]) / min(3, len(totals))
        avg_last = sum(totals[-3:]) / min(3, len(totals))
        trend = "上升" if avg_last - avg_first >= 5 else ("下降" if avg_first - avg_last >= 5 else "平稳")
        dim_sums = {"coverage_50": 0.0, "accuracy_20": 0.0, "structure_15": 0.0, "conciseness_15": 0.0}
        dim_n = 0
        over_limits = 0
        for h in items:
            sc = h.get("scores") or {}
            if all(k in sc for k in dim_sums):
                for k in dim_sums:
                    dim_sums[k] += sc[k]
                dim_n += 1
            over_text = h.get("input_type") == "text" and h.get("text_within_limit") is False
            over_voice_actual = (
                h.get("input_type") == "voice"
                and h.get("duration_source") == "audio_metadata"
                and h.get("voice_within_limit") is False
            )
            if over_text or over_voice_actual:
                over_limits += 1
        n = len(items)
        dim_pct = {
            "要点覆盖(满分50)": round(100 * dim_sums["coverage_50"] / (50 * dim_n), 1) if dim_n else None,
            "准确忠实(满分20)": round(100 * dim_sums["accuracy_20"] / (20 * dim_n), 1) if dim_n else None,
            "逻辑结构(满分15)": round(100 * dim_sums["structure_15"] / (15 * dim_n), 1) if dim_n else None,
            "简洁限时(满分15)": round(100 * dim_sums["conciseness_15"] / (15 * dim_n), 1) if dim_n else None,
        }
        weak_counter = Counter(w for h in items for w in (h.get("weak_spots") or []))
        return {
            "count": n,
            "average": round(sum(totals) / n, 1),
            "best": max(totals),
            "latest": totals[-1],
            "first": totals[0],
            "change_first_to_latest": round(totals[-1] - totals[0], 1),
            "trend": trend,
            "dimension_avg_pct_of_max": dim_pct,
            "limit_overrun_count": over_limits,
            "top_weak_spots": [{"issue": k, "count": v} for k, v in weak_counter.most_common(5)],
            "recent_scores": totals[-8:],
        }

    return {
        "closed_book": block(closed),
        "open_book": block(opened),
        "view_answers_count": sum(1 for h in data.get("history", []) if h.get("event") == "view_answers"),
    }


def main() -> None:
    for stream in (sys.stdin, sys.stdout):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="text-info-trainer session manager")
    parser.add_argument("command", choices=["init", "status", "new-round", "retry", "view-answers", "record", "summary"])
    parser.add_argument("--state", default=DEFAULT_STATE_PATH, help="Path to session.json")
    parser.add_argument("--show-points", action="store_true", help="Include reference_points in status output")
    args = parser.parse_args()

    path = args.state
    data = load_session(path)

    if args.command == "init":
        payload = read_json_stdin()
        if payload:
            for k in ("speech_rate_cpm", "genre", "difficulty", "limit_mode"):
                if k in payload:
                    data["config"][k] = payload[k]
        save_session(path, data)
        out = compact_status(data)
        out["initialized"] = True
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return

    if args.command == "status":
        print(json.dumps(compact_status(data, args.show_points), ensure_ascii=False, indent=2))
        return

    if args.command == "summary":
        print(json.dumps(build_summary(data), ensure_ascii=False, indent=2))
        return

    if args.command == "new-round":
        payload = read_json_stdin()
        pts = payload.get("reference_points") or []
        if not pts:
            print(json.dumps({"error": "reference_points must be non-empty"}, ensure_ascii=False))
            sys.exit(1)
        for p in pts:
            p.setdefault("weight", 2)
            p.setdefault("equivalents", [])
        source_text = payload.get("source_text") or ""
        word_count = payload.get("source_word_count")
        if word_count is None and source_text:
            word_count = count_words(source_text)
        data["round"] = int(data.get("round") or 0) + 1
        data["round_seq"] = int(data.get("round_seq") or 0) + 1
        data["status"] = "awaiting_answer"
        data["open_book"] = False
        data["attempts"] = []
        data["source_title"] = payload.get("source_title", "")
        data["source_text"] = source_text or payload.get("source_summary", "")
        data["source_word_count"] = word_count or 0
        data["source_file"] = payload.get("source_file")
        data["difficulty"] = payload.get("difficulty") or data["config"].get("difficulty")
        data["genre"] = payload.get("genre") or data["config"].get("genre")
        data["reference_points"] = pts
        data["scoring_note"] = payload.get("scoring_note", "")
        save_session(path, data)
        out = compact_status(data)
        out["saved"] = True
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return

    if args.command in ("retry", "view-answers") and not data.get("reference_points"):
        print(json.dumps({"error": "No active round reference points. Start a new round first."}, ensure_ascii=False))
        sys.exit(1)

    if args.command == "retry":
        prior_attempts = len(data.get("attempts") or [])
        # 只要已经出过一轮分或已看过答案，重练就属于开卷（复习性质），不能与首次闭卷成绩直接混比
        data["open_book"] = bool(data.get("open_book")) or prior_attempts > 0
        data["status"] = "awaiting_answer"
        save_session(path, data)
        out = compact_status(data)
        out["note"] = "重练已就绪；参考要点保持不变。open_book=True 表示本轮已暴露过答案，成绩标记为开卷复习分。" if data["open_book"] else "首次闭卷作答前的重练，仍记为闭卷。"
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return

    if args.command == "view-answers":
        data["open_book"] = True
        data["status"] = "closed_viewed"
        data["history"].append({
            "event": "view_answers",
            "round": data["round"],
            "round_seq": data["round_seq"],
            "open_book": True,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        save_session(path, data)
        print(json.dumps({"closed_with_answers": True, "round": data["round"], "scored": False}, ensure_ascii=False, indent=2))
        return

    if args.command == "record":
        payload = read_json_stdin()
        refs = data.get("reference_points") or []
        statuses = payload.get("point_statuses")
        if statuses is None:
            statuses = [p.get("status", "missed") for p in refs]
        if len(statuses) != len(refs):
            print(json.dumps({
                "error": f"point_statuses length ({len(statuses)}) must match reference_points count ({len(refs)})",
            }, ensure_ascii=False))
            sys.exit(1)
        rate = payload.get("speech_rate_cpm") or data["config"].get("speech_rate_cpm", 240.0)
        limit_mode = payload.get("limit_mode") or data["config"].get("limit_mode", "word")
        eval_payload = {
            "input_type": payload.get("input_type", "text"),
            "summary_text": payload.get("summary_text", ""),
            "audio_duration_sec": payload.get("audio_duration_sec"),
            "speech_rate_cpm": rate,
            "limit_mode": limit_mode,
            "reference_points": [
                {"point": r.get("point", ""), "weight": r.get("weight", 2), "status": st}
                for r, st in zip(refs, statuses)
            ],
            "accuracy_score": payload.get("accuracy_score", 0),
            "structure_score": payload.get("structure_score", 0),
            "redundancy_deduction": payload.get("redundancy_deduction", 0),
        }
        result = evaluate(eval_payload)
        open_book = bool(data.get("open_book"))
        attempt_no = len(data.get("attempts") or []) + 1
        entry = {
            "event": "attempt",
            "round": data["round"],
            "round_seq": data["round_seq"],
            "attempt": attempt_no,
            "open_book": open_book,
            "input_type": result["input_type"],
            "total": result["scores"]["total_100"],
            "grade": result["grade"],
            "scores": result["scores"],
            "word_count": result["word_count"],
            "text_within_limit": result["text_within_limit"],
            "duration_sec": result["duration_sec"],
            "duration_source": result["duration_source"],
            "voice_within_limit": result["voice_within_limit"],
            "weak_spots": payload.get("weak_spots") or [],
            "note": payload.get("note", ""),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        data.setdefault("history", []).append(entry)
        data.setdefault("attempts", []).append(entry)
        data["status"] = "scored"
        save_session(path, data)
        out = {
            "saved": True,
            "round": data["round"],
            "attempt": attempt_no,
            "open_book": open_book,
            "evaluation": result,
        }
        print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
