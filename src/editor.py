"""FFmpeg-based vertical Short rendering and subtitle slicing."""

from dataclasses import replace
import logging
from pathlib import Path
import random
import re
import subprocess
import threading
import time
from typing import Callable

from src.config import Settings
from src.highlights import HighlightSegment
from src.monitor import DownloadedVideo
from src.transcribe import transcribe_segment_words, write_karaoke_ass
from src.uploader import _format_yt_title_text, build_hook_caption, generate_clip_hook_title

logger = logging.getLogger(__name__)

_TIME_RE = re.compile(r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})")


def _to_seconds(ts: str) -> float:
    m = _TIME_RE.search(ts)
    if not m:
        return 0.0
    h, m_, s, ms = map(int, m.groups())
    return h * 3600 + m_ * 60 + s + ms / 1000.0


def _fmt_srt_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    total_ms = int(round(seconds * 1000))
    h, rem = divmod(total_ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _clean_cue_text(lines: list[str]) -> str:
    cleaned = [re.sub(r"<[^>]+>", "", ln).strip() for ln in lines]
    return " ".join(t for t in cleaned if t)


def _extract_cues(subtitle_path: Path, start_sec: float, end_sec: float) -> list[tuple[float, float, str]]:
    """Parse SRT/VTT into non-overlapping, deduplicated (start, end, text) cues."""
    raw = subtitle_path.read_text(encoding="utf-8", errors="ignore")
    blocks = re.split(r"\r?\n\r?\n+", raw.strip())
    raw_cues: list[tuple[float, float, str]] = []
    prev_text = ""

    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        time_line_idx = next((i for i, ln in enumerate(lines) if "-->" in ln), None)
        if time_line_idx is None:
            continue

        parts = lines[time_line_idx].split("-->")
        if len(parts) != 2:
            continue
        c_start = _to_seconds(parts[0])
        c_end = _to_seconds(parts[1])
        if c_end <= start_sec or c_start >= end_sec:
            continue

        text_lines = lines[time_line_idx + 1 :]
        text = _clean_cue_text(text_lines)
        if not text:
            continue

        # Remove rolling duplicate prefix carried over from YouTube auto-captions.
        if prev_text and text.startswith(prev_text):
            delta = text[len(prev_text) :].strip()
            text = delta if delta else ""
        if not text or text == prev_text:
            continue
        prev_text = text

        rel_start = max(0.0, c_start - start_sec)
        rel_end = min(end_sec - start_sec, c_end - start_sec)
        if rel_end <= rel_start:
            continue

        # Split long captions into punchy <=5-word chunks proportional to duration.
        words = text.split()
        chunk_size = 5
        if len(words) <= chunk_size:
            raw_cues.append((rel_start, rel_end, text))
        else:
            chunks = [" ".join(words[i : i + chunk_size]) for i in range(0, len(words), chunk_size)]
            step = (rel_end - rel_start) / len(chunks)
            for idx, chunk in enumerate(chunks):
                raw_cues.append((rel_start + idx * step, rel_start + (idx + 1) * step, chunk))

    # Clamp overlapping end times so only one compact caption shows at a time.
    deduped: list[tuple[float, float, str]] = []
    for s, e, txt in raw_cues:
        if deduped and s < deduped[-1][1]:
            ps, _, ptxt = deduped[-1]
            deduped[-1] = (ps, max(ps + 0.05, s - 0.02), ptxt)
        if e > s + 0.05:
            deduped.append((s, e, txt))
    return deduped


def slice_srt_subtitles(
    subtitle_path: Path,
    start_sec: float,
    end_sec: float,
    dest_srt: Path,
) -> bool:
    """Extract and time-shift SRT/VTT cues into a clip-local SRT file."""
    cues = _extract_cues(subtitle_path, start_sec, end_sec)
    if not cues:
        return False

    kept = [
        f"{idx}\n{_fmt_srt_time(s)} --> {_fmt_srt_time(e)}\n{txt}"
        for idx, (s, e, txt) in enumerate(cues, start=1)
    ]
    dest_srt.write_text("\n\n".join(kept) + "\n", encoding="utf-8")
    return True


def _fmt_ass_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    total_cs = int(round(seconds * 100))
    h, rem = divmod(total_cs, 360_000)
    m, rem = divmod(rem, 6_000)
    s, cs = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def slice_ass_subtitles(
    subtitle_path: Path,
    start_sec: float,
    end_sec: float,
    dest_ass: Path,
) -> bool:
    """Write eye-catching, fixed-bottom ASS subtitles sized for 1080x1920 Shorts."""
    cues = _extract_cues(subtitle_path, start_sec, end_sec)
    if not cues:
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
        "Style: ShortCap,Arial,58,&H0000FFFF,&H00FFFFFF,&H00000000,&H96000000,"
        "-1,0,0,0,100,100,0,0,1,5,2,2,70,70,250,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    pop_fx = "{\\fscx88\\fscy88\\t(0,85,\\fscx105\\fscy105)\\t(85,160,\\fscx100\\fscy100)}"
    events = [
        f"Dialogue: 0,{_fmt_ass_time(s)},{_fmt_ass_time(e)},ShortCap,,0,0,0,,{pop_fx}{txt.upper()}"
        for s, e, txt in cues
    ]
    dest_ass.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return True


def _ass_to_plain_text(ass_path: Path) -> str:
    """Extract spoken plain text from an ASS subtitle file."""
    lines: list[str] = []
    for raw in ass_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not raw.startswith("Dialogue:"):
            continue
        parts = raw.split(",", 9)
        if len(parts) < 10:
            continue
        text = re.sub(r"\{[^}]*\}", "", parts[9]).replace("\\N", " ").strip()
        if text:
            lines.append(text)
    return " ".join(lines)


def _wrap_caption(text: str, max_chars: int = 24) -> str:
    """Wrap a short hook caption into at most 2-3 balanced lines."""
    words = text.split()
    lines: list[str] = []
    current: list[str] = []
    for word in words:
        if current and len(" ".join(current)) + 1 + len(word) > max_chars:
            lines.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        lines.append(" ".join(current))
    return "\n".join(lines[:3])


def _escape_drawtext(text: str) -> str:
    """Escape special characters for FFmpeg drawtext filter."""
    return (
        text.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace("%", "\\%")
        .replace("\n", "\\n")
    )


_WEBCAM_CROPS = {
    "top_left": "crop=iw*0.26:ih*0.30:0:0",
    "top_right": "crop=iw*0.26:ih*0.30:iw*0.74:0",
    "bottom_left": "crop=iw*0.26:ih*0.30:0:ih*0.70",
    "bottom_right": "crop=iw*0.26:ih*0.30:iw*0.74:ih*0.70",
}


def _render_hook_png(text: str, dest_png: Path) -> bool:
    """Render a white bold hook title with soft shadow & real color emojis to a 1080x280 RGBA PNG."""
    try:
        from PIL import Image, ImageDraw, ImageFilter, ImageFont
    except ImportError:
        return False

    arial_path = Path("C:/Windows/Fonts/arialbd.ttf")
    emoji_path = Path("C:/Windows/Fonts/seguiemj.ttf")
    if not arial_path.exists():
        return False

    text_font = ImageFont.truetype(str(arial_path), 64)
    emoji_font = ImageFont.truetype(str(emoji_path), 60) if emoji_path.exists() else text_font

    def _is_emoji(ch: str) -> bool:
        cp = ord(ch)
        return cp >= 0x2600 or (0x200D == cp) or (0xFE0F == cp)

    def _split_runs(line: str) -> list[tuple[str, bool]]:
        runs: list[tuple[str, bool]] = []
        buf: list[str] = []
        cur_emoji: bool | None = None
        for ch in line:
            em = _is_emoji(ch)
            if cur_emoji is None or em == cur_emoji:
                buf.append(ch)
                cur_emoji = em
            else:
                runs.append(("".join(buf), cur_emoji))
                buf = [ch]
                cur_emoji = em
        if buf and cur_emoji is not None:
            runs.append(("".join(buf), cur_emoji))
        return runs

    width, height = 1080, 300
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()][:3]
    if not lines:
        return False

    shadow_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    fg_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    s_draw = ImageDraw.Draw(shadow_layer)
    f_draw = ImageDraw.Draw(fg_layer)

    line_h = 84
    total_h = len(lines) * line_h
    y = max(10, (height - total_h) // 2)

    for line in lines:
        runs = _split_runs(line)
        run_widths = []
        for chunk, em in runs:
            fnt = emoji_font if em else text_font
            bbox = f_draw.textbbox((0, 0), chunk, font=fnt)
            run_widths.append(bbox[2] - bbox[0])
        x = max(20, (width - sum(run_widths)) // 2)
        for (chunk, em), rw in zip(runs, run_widths):
            if em:
                f_draw.text((x, y + 4), chunk, font=emoji_font, embedded_color=True)
            else:
                s_draw.text((x, y + 4), chunk, font=text_font, fill=(0, 0, 0, 230))
                f_draw.text((x, y), chunk, font=text_font, fill=(255, 255, 255, 255))
            x += rw + 2
        y += line_h

    blurred_shadow = shadow_layer.filter(ImageFilter.GaussianBlur(radius=7))
    out = Image.alpha_composite(blurred_shadow, fg_layer)
    out.save(dest_png, format="PNG")
    return True


def _resolve_webcam_crop(webcam_corner: str) -> str:
    """Return FFmpeg crop expression for a preset corner or 'custom:x,y,w,h' percentages."""
    if webcam_corner.startswith("custom:"):
        try:
            parts = [float(p.strip()) for p in webcam_corner.split(":", 1)[1].split(",")]
            if len(parts) == 4:
                x_p, y_p, w_p, h_p = parts
                w = max(8.0, min(w_p, 85.0)) / 100.0
                h = max(8.0, min(h_p, 85.0)) / 100.0
                x = max(0.0, min(x_p / 100.0, 1.0 - w))
                y = max(0.0, min(y_p / 100.0, 1.0 - h))
                return f"crop=iw*{w:.3f}:ih*{h:.3f}:iw*{x:.3f}:ih*{y:.3f}"
        except ValueError:
            pass
    return _WEBCAM_CROPS.get(webcam_corner, _WEBCAM_CROPS["top_left"])


def _detect_face_center_x(video_path: Path, start_sec: float, duration: float) -> float:
    """Sample frames in [start_sec, start_sec+duration] and return median face X center (0..1)."""
    try:
        import cv2
        import statistics

        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return 0.5
        centers: list[float] = []
        samples = 7
        for i in range(samples):
            t_ms = (start_sec + (duration * (i + 0.5) / samples)) * 1000.0
            cap.set(cv2.CAP_PROP_POS_MSEC, t_ms)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            h, w = frame.shape[:2]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(40, 40))
            if len(faces) > 0:
                fx, _, fw, _ = max(faces, key=lambda b: b[2] * b[3])
                centers.append((fx + fw / 2.0) / max(1.0, float(w)))
        cap.release()
        if centers:
            return max(0.15, min(0.85, float(statistics.median(centers))))
    except Exception:
        pass
    return 0.5


def _build_filter_complex(
    layout_mode: str,
    ass_filename: str | None,
    title_caption_file: str | None,
    webcam_corner: str = "top_left",
    title_png_idx: int | None = None,
    watermark: str = "",
    face_cx: float = 0.5,
) -> str:
    if layout_mode == "center_crop":
        base = "[0:v]scale=1080:1920:force_original_aspect_ratio=increase:flags=lanczos,crop=1080:1920[vbase]"
    elif layout_mode == "face_track":
        cx = max(0.0, min(1.0, float(face_cx)))
        base = (
            "[0:v]scale=1080:1920:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop=1080:1920:'max(0,min(iw-1080,iw*{cx:.3f}-540))':0[vbase]"
        )
    elif layout_mode == "black_bar":
        base = (
            "[0:v]scale=1210:1920:force_original_aspect_ratio=decrease:flags=lanczos,"
            "crop='min(iw,1080)':'min(ih,1920)',"
            "unsharp=5:5:0.5:5:5:0.0,"
            "pad=1080:1920:(ow-iw)/2:(oh-ih)/2:black[vbase]"
        )
    elif layout_mode == "webcam_top":
        cam_crop = _resolve_webcam_crop(webcam_corner)
        # Top 1080x640 webcam panel + bottom 1080x1280 centered gameplay panel.
        base = (
            f"[0:v]{cam_crop},scale=1080:640:force_original_aspect_ratio=increase:flags=lanczos,crop=1080:640[cam];"
            "[0:v]scale=1080:1280:force_original_aspect_ratio=increase:flags=lanczos,crop=1080:1280[game];"
            "[cam][game]vstack=inputs=2[vbase]"
        )
    else:
        # Crisp 16:9 foreground centered over a zoomed, blurred 9:16 background.
        base = (
            "[0:v]scale=1080:1920:force_original_aspect_ratio=increase,"
            "crop=1080:1920,boxblur=20:5[bg];"
            "[0:v]scale=1080:-2:force_original_aspect_ratio=decrease:flags=lanczos[fg];"
            "[bg][fg]overlay=(W-w)/2:(H-h)/2[vbase]"
        )

    filters: list[str] = [base]
    current = "[vbase]"

    if title_png_idx is not None:
        next_pad = "[vcap]"
        filters.append(f"{current}[{title_png_idx}:v]overlay=(W-w)/2:130{next_pad}")
        current = next_pad
    elif title_caption_file:
        next_pad = "[vcap]"
        if layout_mode == "black_bar":
            filters.append(
                f"{current}drawtext=fontfile='C\\:/Windows/Fonts/arialbd.ttf':"
                f"textfile={title_caption_file}:expansion=none:fontcolor=white:fontsize=62:"
                f"borderw=3:bordercolor=black@0.75:shadowx=0:shadowy=4:shadowcolor=black@0.85:"
                f"x=(w-text_w)/2:y=200:line_spacing=12{next_pad}"
            )
        else:
            filters.append(
                f"{current}drawtext=fontfile='C\\:/Windows/Fonts/arialbd.ttf':"
                f"textfile={title_caption_file}:expansion=none:fontcolor=yellow:fontsize=46:"
                f"borderw=4:bordercolor=black:box=1:boxcolor=black@0.72:boxborderw=18:"
                f"x=(w-text_w)/2:y=140:line_spacing=10{next_pad}"
            )
        current = next_pad

    if watermark.strip():
        esc_wm = _escape_drawtext(watermark.strip())
        next_pad = "[vwm]"
        filters.append(
            f"{current}drawtext=fontfile='C\\:/Windows/Fonts/arialbd.ttf':"
            f"text='{esc_wm}':fontcolor=white@0.42:fontsize=30:"
            f"borderw=2:bordercolor=black@0.5:x=(w-text_w)/2:y=1770{next_pad}"
        )
        current = next_pad

    if ass_filename:
        filters.append(f"{current}ass={ass_filename}[vout]")
    else:
        filters.append(f"{current}null[vout]")

    return ";".join(filters)


_AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".ogg", ".aac"}


def pick_background_music(music_dir: Path) -> Path | None:
    """Pick a random copyright-free music track from music_dir if present."""
    if not music_dir.exists():
        return None
    tracks = [p for p in music_dir.iterdir() if p.is_file() and p.suffix.lower() in _AUDIO_EXTS]
    return random.choice(tracks) if tracks else None


_CACHED_VIDEO_ENCODER: list[str] | None = None


def _detect_video_encoder() -> list[str]:
    """Probe hardware H.264 encoders (NVENC/QSV/AMF) once, falling back to libx264."""
    global _CACHED_VIDEO_ENCODER
    if _CACHED_VIDEO_ENCODER is not None:
        return list(_CACHED_VIDEO_ENCODER)

    candidates = [
        ("h264_nvenc", ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "17"]),
        ("h264_qsv", ["-c:v", "h264_qsv", "-preset", "medium", "-global_quality", "16"]),
        ("h264_amf", ["-c:v", "h264_amf", "-quality", "quality"]),
    ]
    for name, flags in candidates:
        try:
            res = subprocess.run(
                ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=640x360:d=0.1", "-c:v", name, "-f", "null", "-"],
                capture_output=True,
                timeout=4,
            )
            if res.returncode == 0:
                logger.info("Using hardware H.264 encoder: %s", name)
                _CACHED_VIDEO_ENCODER = flags
                return list(flags)
        except Exception:
            continue

    _CACHED_VIDEO_ENCODER = ["-c:v", "libx264", "-preset", "medium", "-crf", "16"]
    return list(_CACHED_VIDEO_ENCODER)


def build_ffmpeg_render_cmd(
    video: DownloadedVideo,
    start_sec: float,
    duration: float,
    filter_complex: str,
    clip_name: str,
    music_path: Path | None = None,
    music_volume: float = 0.12,
    title_png_name: str | None = None,
) -> list[str]:
    """Build ffmpeg command supporting local files, streams, and low-volume background music."""
    cmd = ["ffmpeg", "-y"]
    video_input = str(video.video_path) if video.video_path else str(video.stream_url)
    is_http = video_input.startswith("http")
    if is_http:
        cmd.extend(["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "5"])
    cmd.extend(["-ss", str(start_sec), "-t", str(duration), "-i", video_input])

    next_input_idx = 1
    src_audio_idx = 0
    if not video.video_path and video.audio_stream_url:
        cmd.extend(
            [
                "-reconnect",
                "1",
                "-reconnect_streamed",
                "1",
                "-reconnect_delay_max",
                "5",
                "-ss",
                str(start_sec),
                "-t",
                str(duration),
                "-i",
                video.audio_stream_url,
            ]
        )
        src_audio_idx = 1
        next_input_idx = 2

    fc = filter_complex
    audio_map = f"{src_audio_idx}:a?"
    if title_png_name:
        safe_png = f"./{title_png_name}" if title_png_name.startswith("-") else title_png_name
        cmd.extend(["-i", safe_png])
        next_input_idx += 1

    if music_path and music_path.exists():
        cmd.extend(["-stream_loop", "-1", "-i", str(music_path)])
        bgm_idx = next_input_idx
        next_input_idx += 1
        vol = max(0.01, min(float(music_volume), 1.0))
        fc = (
            f"{fc};[{bgm_idx}:a]volume={vol:.2f}[bgm];"
            f"[{src_audio_idx}:a][bgm]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[aout]"
        )
        audio_map = "[aout]"

    safe_clip = f"./{clip_name}" if clip_name.startswith("-") else clip_name
    cmd.extend(
        [
            "-filter_complex",
            fc,
            "-map",
            "[vout]",
            "-map",
            audio_map,
            *_detect_video_encoder(),
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            "-t",
            str(duration),
            safe_clip,
        ]
    )
    return cmd


def _detect_leading_silence(video_path: Path, start_sec: float, max_trim: float = 2.5) -> float:
    """Return seconds of leading silence/dead-air (0.0..max_trim) to skip so the Short hooks immediately."""
    try:
        cmd = [
            "ffmpeg", "-v", "info",
            "-ss", str(start_sec),
            "-t", str(max_trim + 1.5),
            "-i", str(video_path),
            "-vn", "-af", "silencedetect=noise=-30dB:d=0.6",
            "-f", "null", "-",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        m_start = re.search(r"silence_start:\s*([0-9.]+)", res.stderr)
        m_end = re.search(r"silence_end:\s*([0-9.]+)", res.stderr)
        if m_start and m_end and float(m_start.group(1)) <= 0.35:
            return min(max_trim, round(float(m_end.group(1)), 2))
    except Exception:
        pass
    return 0.0


def _stitch_local_parts(video_path: Path, parts: list[tuple[float, float]], dest_mp4: Path) -> None:
    """Extract and concatenate multiple (start, end) parts from a local video into one MP4."""
    cmd = ["ffmpeg", "-y"]
    fc_parts: list[str] = []
    concat_in: list[str] = []
    for idx, (s, e) in enumerate(parts):
        dur = max(0.5, e - s)
        cmd.extend(["-ss", str(s), "-t", str(dur), "-i", str(video_path)])
        fc_parts.append(f"[{idx}:v]setpts=PTS-STARTPTS[v{idx}];[{idx}:a]asetpts=PTS-STARTPTS[a{idx}]")
        concat_in.append(f"[v{idx}][a{idx}]")
    fc = ";".join(fc_parts) + f";{''.join(concat_in)}concat=n={len(parts)}:v=1:a=1[vout][aout]"
    cmd.extend(["-filter_complex", fc, "-map", "[vout]", "-map", "[aout]", "-c:v", "libx264", "-preset", "fast", "-crf", "15", "-c:a", "aac", "-b:a", "192k", str(dest_mp4)])
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def render_clip(
    video: DownloadedVideo,
    segment: HighlightSegment,
    clip_index: int,
    settings: Settings,
    cancel_event: threading.Event | None = None,
    on_process: Callable[[subprocess.Popen], None] | None = None,
    music_path: Path | None = None,
    custom_hook: str | None = None,
) -> Path:
    """Render a vertical 9:16 MP4 clip for a highlight segment."""
    if cancel_event and cancel_event.is_set():
        raise RuntimeError("Generation cancelled")
    clip_dir = settings.output_dir / video.video_id
    clip_dir.mkdir(parents=True, exist_ok=True)

    clip_name = f"{video.video_id}_clip_{clip_index}.mp4"
    out_path = clip_dir / clip_name

    # If segment-only download was used, read from that clip's local segment file & offset.
    if clip_index in video.segment_sources:
        seg_path, local_start = video.segment_sources[clip_index]
        render_video = replace(video, video_path=seg_path, stream_url=None, audio_stream_url=None)
        render_start = local_start
        render_end = local_start + (segment.end - segment.start)
    elif getattr(segment, "parts", None) and len(segment.parts) >= 2 and video.video_path and video.video_path.exists():
        stitched_path = clip_dir / f"{video.video_id}_clip_{clip_index}_stitched.mp4"
        _stitch_local_parts(video.video_path, segment.parts, stitched_path)
        render_video = replace(video, video_path=stitched_path, stream_url=None, audio_stream_url=None)
        render_start = 0.0
        render_end = round(sum(e - s for s, e in segment.parts), 2)
    else:
        render_video = video
        render_start = segment.start
        render_end = segment.end

    # Trim leading dead-air/silence from local clips so viewers don't swipe away in the first 2s.
    sub_start = segment.start
    if render_video.video_path and render_video.video_path.exists():
        trim = _detect_leading_silence(render_video.video_path, render_start)
        if trim > 0.2 and (render_end - (render_start + trim)) >= 12.0:
            render_start = round(render_start + trim, 2)
            sub_start = round(sub_start + trim, 2)

    ass_filename: str | None = None
    clip_transcript = ""
    if settings.burn_subtitles:
        candidate_ass = clip_dir / f"{video.video_id}_clip_{clip_index}.ass"
        if video.subtitle_path and video.subtitle_path.exists():
            if slice_ass_subtitles(video.subtitle_path, sub_start, segment.end, candidate_ass):
                ass_filename = candidate_ass.name
                clip_transcript = _ass_to_plain_text(candidate_ass)
        elif settings.use_whisper_captions:
            audio_src = render_video.audio_stream_url or render_video.stream_url or render_video.video_path
            if audio_src:
                try:
                    words = transcribe_segment_words(
                        audio_src,
                        render_start,
                        render_end,
                        model_size=settings.whisper_model,
                        cancel_event=cancel_event,
                    )
                    clip_transcript = " ".join(w[0] for w in words)
                    if write_karaoke_ass(words, candidate_ass):
                        ass_filename = candidate_ass.name
                except Exception as exc:
                    logger.warning("Whisper transcription skipped: %s", exc)
    elif video.subtitle_path and video.subtitle_path.exists():
        clip_transcript = " ".join(txt for _, _, txt in _extract_cues(video.subtitle_path, segment.start, segment.end))

    duration = round(render_end - render_start, 2)
    title_caption_file: str | None = None
    title_png_name: str | None = None
    title_png_idx: int | None = None

    hook_title = (custom_hook or "").strip()
    if not hook_title:
        if len(clip_transcript.split()) >= 3:
            fallback = (segment.hook.strip() if getattr(segment, "hook", "") else "") or video.title
            hook_title = generate_clip_hook_title(clip_transcript, fallback, settings)
        else:
            hook_title = (segment.hook.strip() if getattr(segment, "hook", "") else "") or build_hook_caption(video.title)

    pretty = (custom_hook or "").strip() or _format_yt_title_text(hook_title)
    display_hook = _wrap_caption(pretty, max_chars=22) if settings.layout_mode == "black_bar" else _wrap_caption(hook_title)
    hook_file = clip_dir / f"{video.video_id}_clip_{clip_index}_hook.txt"
    hook_file.write_text(display_hook, encoding="utf-8")

    if settings.burn_title_caption:
        if settings.layout_mode == "black_bar":
            hook_png = clip_dir / f"{video.video_id}_clip_{clip_index}_hook.png"
            if _render_hook_png(display_hook, hook_png):
                title_png_name = hook_png.name
                title_png_idx = 1 if (render_video.video_path or not render_video.audio_stream_url) else 2
            else:
                clean_text = re.sub(r"[^\x00-\x7F]+", "", pretty).strip()
                hook_file.write_text(_wrap_caption(clean_text or pretty, max_chars=22), encoding="utf-8")
        title_caption_file = hook_file.name

    face_cx = 0.5
    if settings.layout_mode == "face_track" and render_video.video_path and render_video.video_path.exists():
        face_cx = _detect_face_center_x(render_video.video_path, render_start, duration)

    filter_complex = _build_filter_complex(
        settings.layout_mode,
        ass_filename,
        title_caption_file,
        webcam_corner=settings.webcam_corner,
        title_png_idx=title_png_idx,
        watermark=getattr(settings, "channel_watermark", ""),
        face_cx=face_cx,
    )

    selected_music = music_path
    if selected_music is None and settings.music_enabled:
        selected_music = pick_background_music(settings.music_dir)

    cmd = build_ffmpeg_render_cmd(
        render_video,
        render_start,
        duration,
        filter_complex,
        clip_name,
        music_path=selected_music,
        music_volume=settings.music_volume,
        title_png_name=title_png_name,
    )
    logger.info("Rendering %s (%.1fs -> %.1fs)", clip_name, segment.start, segment.end)
    ffmpeg_log = clip_dir / f"{video.video_id}_clip_{clip_index}.ffmpeg.log"
    with ffmpeg_log.open("w", encoding="utf-8", errors="ignore") as log_f:
        proc = subprocess.Popen(cmd, cwd=clip_dir, stdout=subprocess.DEVNULL, stderr=log_f)
        if on_process:
            on_process(proc)
        while proc.poll() is None:
            if cancel_event and cancel_event.is_set():
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise RuntimeError("Generation cancelled")
            time.sleep(0.2)

    if proc.returncode != 0:
        err = ffmpeg_log.read_text(encoding="utf-8", errors="ignore") if ffmpeg_log.exists() else ""
        raise subprocess.CalledProcessError(proc.returncode, cmd, stderr=err)
    ffmpeg_log.unlink(missing_ok=True)
    return out_path
