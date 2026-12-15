"""Highlight detection using YouTube Most-Replayed heatmaps or fallback heuristics."""

from dataclasses import dataclass, field
import json
import logging
import re

from src.ai_client import generate_ai_text
from src.config import Settings
from src.monitor import DownloadedVideo

logger = logging.getLogger(__name__)


@dataclass
class HighlightSegment:
    """A candidate clip interval in seconds (optionally composed of multiple parts)."""

    start: float
    end: float
    score: float
    reason: str
    hook: str = ""
    parts: list[tuple[float, float]] = field(default_factory=list)


def _overlaps(a_start: float, a_end: float, chosen: list[HighlightSegment], min_gap: float = 15.0) -> bool:
    for seg in chosen:
        if not (a_end + min_gap <= seg.start or a_start - min_gap >= seg.end):
            return True
    return False


def select_highlights(video: DownloadedVideo, settings: Settings) -> list[HighlightSegment]:
    """Select up to max_clips_per_video non-overlapping highlight segments."""
    max_clips = max(1, video.creator.max_clips_per_video)
    target_len = min(
        settings.clip_max_seconds,
        max(settings.clip_min_seconds, 42),
    )

    if video.duration <= settings.clip_min_seconds:
        return []

    if (settings.gemini_api_key or settings.ollama_model) and video.subtitle_path and video.subtitle_path.exists():
        ai_segments = _from_gemini(video, settings, target_len, max_clips)
        if ai_segments:
            return ai_segments

    if video.heatmap:
        return _from_heatmap(video.heatmap, video.duration, target_len, max_clips)

    if video.subtitle_path and video.subtitle_path.exists():
        sub_segments = _from_subtitle_peaks(video.subtitle_path, video.duration, target_len, max_clips)
        if sub_segments:
            return sub_segments

    if getattr(video, "comments", None):
        cmt_segments = _from_comment_timestamps(
            video.comments,
            video.duration,
            target_len,
            max_clips,
            video_title=video.title,
            settings=settings,
        )
        if cmt_segments:
            return cmt_segments

    logger.info("No heatmap for %s; using evenly spaced fallback segments", video.video_id)
    return _fallback_segments(video.duration, target_len, max_clips)


def _compact_transcript_for_ai(subtitle_path, max_chars: int = 40000) -> str:
    """Convert SRT/VTT into deduplicated `[123s] text` lines covering the whole video."""
    raw = subtitle_path.read_text(encoding="utf-8", errors="ignore")
    lines_out: list[str] = []
    prev = ""
    for block in re.split(r"\r?\n\r?\n+", raw.strip()):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        t_idx = next((i for i, ln in enumerate(lines) if "-->" in ln), None)
        if t_idx is None:
            continue
        start_s = int(_parse_ts(lines[t_idx].split("-->")[0]))
        text = re.sub(r"<[^>]+>", "", " ".join(lines[t_idx + 1 :])).strip()
        if not text:
            continue
        if prev and text.startswith(prev):
            text = text[len(prev) :].strip()
        if not text or text == prev:
            continue
        prev = text
        lines_out.append(f"[{start_s}s] {text}")

    joined = "\n".join(lines_out)
    if len(joined) <= max_chars:
        return joined
    # Sample evenly across the entire video so late-video clutches are never cut off.
    step = max(2, len(lines_out) // (max_chars // 45))
    return "\n".join(lines_out[::step])[:max_chars]


def _from_gemini(
    video: DownloadedVideo,
    settings: Settings,
    target_len: float,
    max_clips: int,
) -> list[HighlightSegment]:
    """Use Gemini Flash on the full timestamped transcript to pick viral Short intervals."""
    try:
        from google import genai

        transcript_snippet = _compact_transcript_for_ai(video.subtitle_path)
        if not transcript_snippet.strip():
            return []

        heatmap_hint = ""
        if video.heatmap:
            top_peaks = sorted(video.heatmap, key=lambda b: float(b.get("value", 0.0)), reverse=True)[:8]
            peak_secs = ", ".join(f"{int((float(p['start_time']) + float(p['end_time'])) / 2)}s" for p in top_peaks)
            heatmap_hint = f"\nMost-Replayed YouTube audience peaks (seconds): {peak_secs}\n"

        min_len = max(15, int(settings.clip_min_seconds))
        max_len = max(min_len + 5, int(settings.clip_max_seconds))
        prompt = (
            f"You are an expert YouTube Shorts viral editor.\n"
            f"From the timestamped transcript below (each line is [seconds] spoken text), pick the top {max_clips} "
            f"MOST VIRAL non-overlapping moments between 0 and {int(video.duration)} seconds.\n\n"
            "ONLY select moments that are clearly one of:\n"
            "- FUNNY (hilarious joke, roast, fail, contagious laugh)\n"
            "- CLUTCH / STRONG (insane 1v4/1v3, comeback, crazy skill, hype win)\n"
            "- MOTIVATION (inspiring speech, mindset, hard work, never give up)\n"
            "- EMOTIONAL / SHOCKING (heartfelt moment, goosebumps, disbelief, big reaction)\n"
            "IGNORE casual chatting, slow looting, intros, and boring gameplay.\n\n"
            "Rules:\n"
            f"1. Duration: each clip MUST be {min_len} to {max_len} seconds long.\n"
            "2. Strong 0-2s Hook: start RIGHT at the emotional/funny/clutch setup.\n"
            "3. Complete Payoff: end RIGHT AFTER the punchline, win, or reaction.\n"
            "4. Understand both English and Hindi/Hinglish.\n"
            f"{heatmap_hint}\n"
            'Return ONLY a JSON array like: [{"start": 145.0, "end": 170.0, "hook": "4-7 WORD VIRAL HOOK"}]\n\n'
            f"Video Title: {video.title}\n"
            f"Transcript:\n{transcript_snippet}"
        )
        raw_resp = generate_ai_text(prompt, settings, timeout_sec=20.0)
        match = re.search(r"\[.*\]", raw_resp or "", re.DOTALL)
        if not match:
            return []
        items = json.loads(match.group(0))
        chosen: list[HighlightSegment] = []
        for item in items:
            if len(chosen) >= max_clips:
                break
            s = max(0.0, float(item["start"]))
            e = min(video.duration, float(item["end"]))
            hook = re.sub(r'["\'`#*]+', "", str(item.get("hook") or "")).strip().upper()
            if e - s >= 12.0 and not _overlaps(s, e, chosen):
                chosen.append(HighlightSegment(round(s, 2), round(e, 2), 0.99, "gemini_ai", hook=hook))
        return sorted(chosen, key=lambda x: x.start)
    except Exception as exc:
        logger.warning("Gemini highlight detection failed (%s); falling back", exc)
        return []


def _from_heatmap(
    heatmap: list[dict[str, float]],
    duration: float,
    target_len: float,
    max_clips: int,
) -> list[HighlightSegment]:
    # Sort heatmap buckets by engagement intensity descending.
    ranked = sorted(heatmap, key=lambda b: float(b.get("value", 0.0)), reverse=True)
    chosen: list[HighlightSegment] = []

    for bucket in ranked:
        if len(chosen) >= max_clips:
            break
        peak_mid = (float(bucket["start_time"]) + float(bucket["end_time"])) / 2.0
        start = max(0.0, peak_mid - target_len * 0.4)
        end = min(duration, start + target_len)
        if end - start < 15.0:
            continue
        if _overlaps(start, end, chosen):
            continue

        chosen.append(
            HighlightSegment(
                start=round(start, 2),
                end=round(end, 2),
                score=float(bucket.get("value", 0.0)),
                reason="youtube_heatmap_peak",
            )
        )

    return sorted(chosen, key=lambda s: s.start)


_TS_RE = re.compile(r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})")
_EXCITE_WORDS = {
    # Clutch / Strong / Hype
    "clutch", "insane", "crazy", "omg", "what", "wait", "watch", "headshot",
    "knocked", "killed", "dead", "win", "won", "comeback", "1v4", "1v3", "1v2",
    "booyah", "chicken", "wwcd", "snipe", "wipe", "squad", "op", "strong",
    "beast", "godlike", "impossible", "unbelievable", "champion", "winner",
    # Funny / Comedy / Roast
    "funny", "lol", "haha", "laugh", "roast", "troll", "scam", "prank", "wtf",
    "shocked", "pagal", "kya", "bhai",
    # Motivation / Emotional / Respect
    "motivation", "dream", "believe", "grind", "focus", "mindset", "respect",
    "proud", "sacrifice", "never", "emotional", "cry", "tears", "heart",
    "love", "family", "legend", "goosebumps", "finally", "dil", "jeeta",
}


def _parse_ts(ts: str) -> float:
    m = _TS_RE.search(ts)
    if not m:
        return 0.0
    h, m_, s, ms = map(int, m.groups())
    return h * 3600 + m_ * 60 + s + ms / 1000.0


def _from_subtitle_peaks(
    subtitle_path,
    duration: float,
    target_len: float,
    max_clips: int,
) -> list[HighlightSegment]:
    """Score subtitle windows by speech excitement & density when no heatmap exists."""
    raw = subtitle_path.read_text(encoding="utf-8", errors="ignore")
    cues: list[tuple[float, str]] = []
    for block in re.split(r"\r?\n\r?\n+", raw.strip()):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        t_idx = next((i for i, ln in enumerate(lines) if "-->" in ln), None)
        if t_idx is None:
            continue
        start_s = _parse_ts(lines[t_idx].split("-->")[0])
        text = re.sub(r"<[^>]+>", "", " ".join(lines[t_idx + 1 :])).strip()
        if text and start_s < max(0.0, duration - 15.0):
            cues.append((start_s, text))

    if not cues:
        return []

    scored: list[tuple[float, float]] = []
    for idx, (s, _) in enumerate(cues):
        win_end = min(duration, s + target_len)
        if win_end - s < 15.0:
            continue
        win_texts = [txt for ts, txt in cues[idx:] if ts < win_end]
        joined = " ".join(win_texts)
        words = re.findall(r"[a-z0-9]+", joined.lower())
        score = len(words) * 0.08 + sum(4.0 for w in words if w in _EXCITE_WORDS)
        score += joined.count("!") * 2.0 + joined.count("?") * 1.5
        scored.append((score, s))

    scored.sort(reverse=True)
    chosen: list[HighlightSegment] = []
    for score, s in scored:
        if len(chosen) >= max_clips:
            break
        end = min(duration, s + target_len)
        if not _overlaps(s, end, chosen):
            chosen.append(HighlightSegment(round(s, 2), round(end, 2), round(score, 2), "speech_peak"))

    return sorted(chosen, key=lambda seg: seg.start)


_CMT_TS_RE = re.compile(r"\b(?:(\d{1,2}):)?(\d{1,2}):(\d{2})\b")


_BORING_COMMENT_WORDS = ("match 1", "match 2", "match 3", "match 4", "lobby", "stream start", "intro", "schedule", "standings", "points table")


def _from_comment_timestamps(
    comments: list[dict],
    duration: float,
    target_len: float,
    max_clips: int,
    video_title: str = "",
    settings: Settings | None = None,
) -> list[HighlightSegment]:
    """Extract viewer-highlighted viral moments from timestamped YouTube comments."""
    candidates: list[tuple[int, float, str]] = []
    for cmt in comments:
        text = str(cmt.get("text") or "").strip()
        if not text:
            continue
        lower = text.lower()
        if any(b in lower for b in _BORING_COMMENT_WORDS):
            continue
        likes = int(cmt.get("like_count") or 0)
        matches = list(_CMT_TS_RE.finditer(text))
        if not matches:
            continue
        # Take at most one timestamp per comment (avoid duplicating the same comment).
        m = matches[0]
        h = int(m.group(1) or 0)
        mins = int(m.group(2))
        secs = int(m.group(3))
        if mins >= 60 or secs >= 60:
            continue
        ts = float(h * 3600 + mins * 60 + secs)
        if 5.0 <= ts < max(0.0, duration - 12.0):
            clean_note = _CMT_TS_RE.sub("", text).strip(" ,-:|•\n\t")
            note_words = [w for w in clean_note.split() if not w.startswith(":")]
            hook = " ".join(note_words[:7]).upper() if len(note_words) >= 2 else ""
            candidates.append((likes, ts, clean_note[:140] or hook))

    if not candidates:
        return []

    # Let AI (Ollama or Gemini) rank & filter the most viral/funny/clutch comment timestamps.
    if settings and (settings.ollama_model or settings.gemini_api_key) and len(candidates) > 1:
        try:
            lines = "\n".join(
                f"- ts={int(ts)}s likes={likes} comment={note}"
                for likes, ts, note in candidates[:30]
            )
            prompt = (
                f"You are a viral YouTube Shorts editor.\n"
                f"Below are viewer-commented timestamps from '{video_title}'.\n"
                f"Pick up to {max_clips} moments that are ONLY: FUNNY, MOTIVATION, CLUTCH/STRONG, or EMOTIONAL "
                f"(skip neutral timestamps like match starts, lobby, or random chatter).\n"
                'Return ONLY a JSON array like [{"ts": 11518, "hook": "4-7 WORD VIRAL HOOK"}].\n\n'
                f"{lines}"
            )
            raw_resp = generate_ai_text(prompt, settings, timeout_sec=18.0)
            match = re.search(r"\[.*\]", raw_resp or "", re.DOTALL)
            if match:
                items = json.loads(match.group(0))
                ai_chosen: list[HighlightSegment] = []
                for item in items:
                    if len(ai_chosen) >= max_clips:
                        break
                    ts = float(item["ts"])
                    start = max(0.0, ts - 7.0)
                    end = min(duration, start + target_len)
                    hook = re.sub(r'["\'`#*]+', "", str(item.get("hook") or "")).strip().upper()
                    if end - start >= 12.0 and not _overlaps(start, end, ai_chosen):
                        ai_chosen.append(
                            HighlightSegment(round(start, 2), round(end, 2), 0.99, "comment_timestamp_ai", hook=hook)
                        )
                if ai_chosen:
                    return sorted(ai_chosen, key=lambda seg: seg.start)
        except Exception as exc:
            logger.warning("Gemini comment-timestamp ranking failed (%s); using like-count ranking", exc)

    def _cmt_rank(item: tuple[int, float, str]) -> float:
        likes, _, note = item
        low_words = set(re.findall(r"[a-z0-9]+", note.lower()))
        kw_hits = sum(1 for w in low_words if w in _EXCITE_WORDS)
        emoji_hits = sum(1 for ch in ("😂", "💀", "😭", "🔥", "❤", "😱", "💪", "🥹") if ch in note)
        return float(likes) + kw_hits * 20.0 + emoji_hits * 15.0

    candidates.sort(key=_cmt_rank, reverse=True)
    chosen: list[HighlightSegment] = []
    for likes, ts, note in candidates:
        if len(chosen) >= max_clips:
            break
        start = max(0.0, ts - 7.0)
        end = min(duration, start + target_len)
        note_words = [w for w in note.split() if not w.startswith(":")]
        hook = " ".join(note_words[:7]).upper() if len(note_words) >= 2 else ""
        if end - start >= 12.0 and not _overlaps(start, end, chosen):
            chosen.append(
                HighlightSegment(
                    round(start, 2),
                    round(end, 2),
                    float(likes),
                    "comment_timestamp",
                    hook=hook,
                )
            )
    return sorted(chosen, key=lambda seg: seg.start)


def _parse_hms(token: str) -> float | None:
    parts = [p.strip() for p in token.strip().split(":")]
    if not all(p.isdigit() for p in parts) or not (1 <= len(parts) <= 3):
        return None
    nums = [int(p) for p in parts]
    if len(nums) == 1:
        return float(nums[0])
    if len(nums) == 2:
        return float(nums[0] * 60 + nums[1])
    return float(nums[0] * 3600 + nums[1] * 60 + nums[2])


def parse_custom_timestamps(
    raw: str,
    duration: float,
    target_len: float = 42.0,
) -> list[HighlightSegment]:
    """Parse user-entered timestamps like '3:11:58, 12:30-13:10' into HighlightSegments."""
    segments: list[HighlightSegment] = []
    for part in re.split(r"[,;\n]+", raw or ""):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            left, right = token.split("-", 1)
            s = _parse_hms(left)
            e = _parse_hms(right)
            if s is None or e is None or e <= s + 3.0:
                continue
            start = max(0.0, s)
            end = min(duration, e) if duration > 0 else e
        else:
            ts = _parse_hms(token)
            if ts is None:
                continue
            start = max(0.0, ts - 7.0)
            end = min(duration, start + target_len) if duration > 0 else start + target_len
        if end - start >= 5.0:
            segments.append(HighlightSegment(round(start, 2), round(end, 2), 1.0, "custom_timestamp"))
    return segments


def _fallback_segments(duration: float, target_len: float, max_clips: int) -> list[HighlightSegment]:
    # Skip the first 10% (intros) and last 10% (outros) when picking fallback clips.
    usable_start = duration * 0.10
    usable_end = duration * 0.90
    if usable_end - usable_start < target_len:
        start = max(0.0, (duration - target_len) / 2.0)
        return [HighlightSegment(round(start, 2), round(min(duration, start + target_len), 2), 0.5, "center_fallback")]

    step = (usable_end - usable_start - target_len) / max(1, max_clips)
    segments: list[HighlightSegment] = []
    for idx in range(max_clips):
        start = usable_start + idx * step
        end = min(duration, start + target_len)
        if not _overlaps(start, end, segments):
            segments.append(HighlightSegment(round(start, 2), round(end, 2), 0.5, "spaced_fallback"))
    return segments
