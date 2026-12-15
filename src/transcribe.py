"""Local Whisper transcription and word-by-word karaoke ASS subtitle generation."""

import logging
from pathlib import Path
import subprocess
import tempfile
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)

_MODEL_CACHE: dict[str, Any] = {}


def _get_whisper_model(model_size: str):
    if model_size not in _MODEL_CACHE:
        from faster_whisper import WhisperModel

        logger.info("Loading faster-whisper model '%s' on CPU (int8)...", model_size)
        _MODEL_CACHE[model_size] = WhisperModel(model_size, device="cpu", compute_type="int8")
    return _MODEL_CACHE[model_size]


def transcribe_segment_words(
    video_source: Path | str,
    start_sec: float,
    end_sec: float,
    model_size: str = "tiny",
    cancel_event: threading.Event | None = None,
) -> list[tuple[str, float, float]]:
    """Extract segment audio and transcribe word-level timestamps with faster-whisper."""
    duration = max(0.5, end_sec - start_sec)
    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / "segment.wav"
        cmd = ["ffmpeg", "-y"]
        if str(video_source).startswith("http"):
            cmd.extend(["-rw_timeout", "15000000"])
        cmd.extend(
            [
                "-ss",
                str(start_sec),
                "-t",
                str(duration),
                "-i",
                str(video_source),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                str(wav_path),
            ]
        )
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        deadline = time.monotonic() + 90.0
        while proc.poll() is None:
            if (cancel_event and cancel_event.is_set()) or time.monotonic() > deadline:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise RuntimeError("Audio extraction cancelled or timed out")
            time.sleep(0.2)
        if proc.returncode != 0:
            raise subprocess.CalledProcessError(proc.returncode, cmd)

        model = _get_whisper_model(model_size)
        segments, _ = model.transcribe(
            str(wav_path),
            word_timestamps=True,
            vad_filter=True,
            language="en",
            condition_on_previous_text=False,
        )
        words: list[tuple[str, float, float]] = []
        for seg in segments:
            if getattr(seg, "no_speech_prob", 0.0) > 0.7:
                continue
            for w in seg.words or []:
                text = (w.word or "").strip()
                if not text:
                    continue
                ws = max(0.0, float(w.start))
                we = max(ws + 0.06, float(w.end))
                words.append((text, ws, we))
        return words


def _fmt_ass_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    total_cs = int(round(seconds * 100))
    h, rem = divmod(total_cs, 360_000)
    m, rem = divmod(rem, 6_000)
    s, cs = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def write_karaoke_ass(words: list[tuple[str, float, float]], dest_ass: Path) -> bool:
    """Write word-highlighted 1080x1920 ASS captions fixed at the bottom."""
    if not words:
        return False

    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        "PlayResX: 1080\n"
        "PlayResY: 1920\n"
        "WrapStyle: 2\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: WordPop,Arial,62,&H0000FFFF,&H00FFFFFF,&H00000000,&H96000000,"
        "-1,0,0,0,100,100,0,0,1,5,2,2,70,70,250,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    events: list[str] = []
    chunk_size = 4
    for i in range(0, len(words), chunk_size):
        chunk = words[i : i + chunk_size]
        c_start = chunk[0][1]
        c_end = chunk[-1][2]
        if i + chunk_size < len(words):
            next_start = words[i + chunk_size][1]
            c_end = min(c_end, max(c_start + 0.1, next_start - 0.02))

        parts: list[str] = []
        cursor = c_start
        for word, ws, we in chunk:
            gap_cs = max(0, int(round((ws - cursor) * 100)))
            dur_cs = max(6, int(round((we - ws) * 100)))
            if gap_cs > 0:
                parts.append(f"{{\\k{gap_cs}}}")
            parts.append(f"{{\\kf{dur_cs}}}{word.upper()} ")
            cursor = we

        pop_fx = "{\\fscx85\\fscy85\\t(0,90,\\fscx106\\fscy106)\\t(90,170,\\fscx100\\fscy100)}"
        events.append(
            f"Dialogue: 0,{_fmt_ass_time(c_start)},{_fmt_ass_time(c_end)},WordPop,,0,0,0,,{pop_fx}{''.join(parts).strip()}"
        )

    dest_ass.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return True
