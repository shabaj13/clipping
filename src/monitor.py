"""Channel monitoring, permission verification, and video downloading via yt-dlp."""

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import logging
from pathlib import Path
import subprocess
import threading
from typing import Any, Callable
from urllib.parse import quote_plus

import yt_dlp
from yt_dlp.utils import download_range_func

from src.config import CreatorConfig, Settings
from src.state import StateStore

logger = logging.getLogger(__name__)


@dataclass
class DownloadedVideo:
    """Metadata and local file paths (or direct stream URLs) for a source video."""

    video_id: str
    title: str
    webpage_url: str
    duration: float
    creator: CreatorConfig
    video_path: Path | None
    subtitle_path: Path | None
    heatmap: list[dict[str, float]]
    stream_url: str | None = None
    audio_stream_url: str | None = None
    segment_sources: dict[int, tuple[Path, float]] = field(default_factory=dict)
    comments: list[dict[str, Any]] = field(default_factory=list)


def is_creative_commons(info: dict[str, Any]) -> bool:
    """Check whether yt-dlp metadata indicates a Creative Commons license."""
    license_str = str(info.get("license") or "").lower()
    return "creative commons" in license_str or "cc-by" in license_str


def is_eligible_video(
    info: dict[str, Any],
    creator: CreatorConfig,
    settings: Settings,
    ignore_age: bool = False,
) -> tuple[bool, str]:
    """Validate duration, live status, and creator license rules."""
    if info.get("is_live") or info.get("live_status") == "is_live":
        return False, "livestream still in progress"

    duration = float(info.get("duration") or 0)
    if duration < settings.min_source_duration_seconds:
        return False, f"too short ({duration:.0f}s)"
    if duration > settings.max_source_duration_seconds:
        return False, f"too long ({duration:.0f}s)"

    if creator.require_creative_commons and not is_creative_commons(info):
        return False, "license is not Creative Commons"

    if not ignore_age and settings.max_video_age_days > 0 and info.get("upload_date"):
        try:
            uploaded = datetime.strptime(str(info["upload_date"]), "%Y%m%d").replace(
                tzinfo=timezone.utc
            )
            cutoff = datetime.now(timezone.utc) - timedelta(days=settings.max_video_age_days)
            if uploaded < cutoff:
                return False, f"older than {settings.max_video_age_days} days ({info['upload_date']})"
        except ValueError:
            pass

    return True, "ok"


def fetch_recent_video_urls(creator: CreatorConfig, limit: int) -> list[str]:
    """Return recent video URLs from a creator's channel without downloading."""
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": True,
        "playlistend": limit,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(creator.channel_url, download=False)

    entries = info.get("entries") or []
    urls: list[str] = []
    for entry in entries:
        video_id = entry.get("id")
        url = entry.get("url") or (f"https://www.youtube.com/watch?v={video_id}" if video_id else None)
        if url and "/shorts/" not in url:
            urls.append(url)
    return urls


def rank_trending_entries(entries: list[dict[str, Any]], max_videos: int) -> list[dict[str, Any]]:
    """Deduplicate search entries, skip Shorts, and sort by view_count descending."""
    seen: set[str] = set()
    candidates: list[dict[str, Any]] = []
    for entry in entries:
        vid = entry.get("id")
        if not vid or vid in seen:
            continue
        url = entry.get("url") or f"https://www.youtube.com/watch?v={vid}"
        if "/shorts/" in url:
            continue
        seen.add(vid)
        candidates.append(
            {
                "id": vid,
                "url": f"https://www.youtube.com/watch?v={vid}",
                "channel": entry.get("channel") or entry.get("uploader") or "Unknown Creator",
                "view_count": int(entry.get("view_count") or 0),
                "title": entry.get("title") or vid,
            }
        )

    candidates.sort(key=lambda item: item["view_count"], reverse=True)
    return candidates[:max_videos]


def search_trending_videos(
    queries: list[str],
    results_per_query: int,
    max_videos: int,
    sort_by_date: bool = True,
) -> list[dict[str, Any]]:
    """Search YouTube for recent trending videos matching queries and return top hits by views."""
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": True,
        "playlistend": results_per_query,
    }
    raw_entries: list[dict[str, Any]] = []
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        for query in queries:
            if sort_by_date:
                # sp=EgIIAw%3D%3D filters YouTube search results to "This week".
                search_url = f"https://www.youtube.com/results?search_query={quote_plus(query)}&sp=EgIIAw%3D%3D"
            else:
                search_url = f"ytsearch{results_per_query}:{query}"
            info = ydl.extract_info(search_url, download=False)
            raw_entries.extend(info.get("entries") or [])

    return rank_trending_entries(raw_entries, max_videos)


def _base_ydl_opts(settings: Settings | None = None) -> dict[str, Any]:
    opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "js_runtimes": {"node": {}},
    }
    if not settings:
        return opts
    if settings.cookies_file.exists():
        opts["cookiefile"] = str(settings.cookies_file)
    elif settings.yt_dlp_cookies_from_browser:
        opts["cookiesfrombrowser"] = (settings.yt_dlp_cookies_from_browser,)
    return opts


def _extract_with_fallback(
    video_url: str,
    opts: dict[str, Any],
    download: bool,
) -> dict[str, Any]:
    """Try default+node (1080p) first, then cookie-authenticated opts, then android fallback."""
    no_cookie_opts = {
        k: v
        for k, v in opts.items()
        if k not in ("cookiefile", "cookiesfrombrowser")
    }
    # 1. Default yt-dlp client with Node JS runtime gives full 1080p formats.
    try:
        with yt_dlp.YoutubeDL(no_cookie_opts) as ydl:
            return ydl.extract_info(video_url, download=download)
    except yt_dlp.utils.DownloadError as first_err:
        logger.warning("Default client failed (%s); retrying with cookie config", first_err)
        # 2. Cookie-authenticated default client (1080p).
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                return ydl.extract_info(video_url, download=download)
        except yt_dlp.utils.DownloadError as second_err:
            logger.warning("Cookie client failed (%s); falling back to android client", second_err)
            # 3. Android client fallback (may be 360p on SABR videos, but bypasses some bot checks).
            android_opts = {
                **no_cookie_opts,
                "extractor_args": {"youtube": {"player_client": ["android"]}},
            }
            with yt_dlp.YoutubeDL(android_opts) as ydl:
                return ydl.extract_info(video_url, download=download)


def inspect_stream(
    video_url: str,
    creator: CreatorConfig,
    settings: Settings,
    state: StateStore,
    force: bool = False,
) -> DownloadedVideo | None:
    """Resolve direct stream URL + subtitles without downloading the full video file."""
    target_dir = settings.downloads_dir / "subs"
    target_dir.mkdir(parents=True, exist_ok=True)
    probe_opts = {
        **_base_ydl_opts(settings),
        "format": "bv*[height<=1080]+ba/b[height<=1080]/b/best",
        "skip_download": True,
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": ["en", "hi", "en-IN", "en-orig"],
        "subtitlesformat": "srt/vtt",
        "outtmpl": str(target_dir / "%(id)s.%(ext)s"),
    }
    info = _extract_with_fallback(video_url, probe_opts, download=False)
    video_id = str(info["id"])
    if not force and state.is_processed(video_id):
        logger.info("Skipping %s (already processed)", video_id)
        return None

    eligible, reason = is_eligible_video(info, creator, settings, ignore_age=force)
    if not eligible:
        logger.info("Skipping %s (%s): %s", video_id, info.get("title"), reason)
        state.mark_processed(video_id, creator.name, f"skipped:{reason}")
        return None

    # Fetch lightweight subtitle files without downloading video media.
    try:
        _extract_with_fallback(video_url, probe_opts, download=True)
    except Exception:
        pass

    sub_candidates = list(target_dir.glob(f"{video_id}*.srt")) + list(target_dir.glob(f"{video_id}*.vtt"))
    subtitle_path = sub_candidates[0] if sub_candidates else None

    req_fmts = info.get("requested_formats") or []
    if len(req_fmts) >= 2:
        stream_url = req_fmts[0].get("url")
        audio_stream_url = req_fmts[1].get("url")
    else:
        stream_url = info.get("url")
        audio_stream_url = None

    if not stream_url:
        raise ValueError(f"No stream URL returned for {video_id}")
    if "noclen=1" in stream_url or (audio_stream_url and "noclen=1" in audio_stream_url):
        logger.info("Stream %s has noclen=1 (unseekable live VOD); falling back to full download", video_id)
        return inspect_and_download(video_url, creator, settings, state, force=force)

    return DownloadedVideo(
        video_id=video_id,
        title=str(info.get("title") or video_id),
        webpage_url=str(info.get("webpage_url") or video_url),
        duration=float(info.get("duration") or 0),
        creator=creator,
        video_path=None,
        subtitle_path=subtitle_path,
        heatmap=list(info.get("heatmap") or []),
        stream_url=stream_url,
        audio_stream_url=audio_stream_url,
    )


def probe_video_metadata(
    video_url: str,
    creator: CreatorConfig,
    settings: Settings,
    state: StateStore,
    force: bool = False,
) -> DownloadedVideo | None:
    """Probe metadata only (no download): returns a DownloadedVideo shell with no video_path.

    This is the fast first step of the two-phase pipeline.  After calling this you can
    select highlight segments and then call download_video_segments() to fetch only the
    needed time ranges, avoiding a full-video download.
    """
    probe_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "extractor_args": {"youtube": {"player_client": ["android"]}},
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": ["en", "hi", "en-IN", "en-orig"],
        "subtitlesformat": "srt/vtt",
    }
    target_dir = settings.downloads_dir / "subs"
    target_dir.mkdir(parents=True, exist_ok=True)
    probe_opts["outtmpl"] = str(target_dir / "%(id)s.%(ext)s")

    try:
        with yt_dlp.YoutubeDL(probe_opts) as ydl:
            info = ydl.extract_info(video_url, download=True)
    except yt_dlp.utils.DownloadError:
        opts = {**_base_ydl_opts(settings), **probe_opts}
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(video_url, download=True)

    video_id = str(info["id"])
    if not force and state.is_processed(video_id):
        logger.info("Skipping %s (already processed)", video_id)
        return None

    eligible, reason = is_eligible_video(info, creator, settings, ignore_age=force)
    if not eligible:
        logger.info("Skipping %s (%s): %s", video_id, info.get("title"), reason)
        state.mark_processed(video_id, creator.name, f"skipped:{reason}")
        return None

    sub_candidates = list(target_dir.glob(f"{video_id}*.srt")) + list(target_dir.glob(f"{video_id}*.vtt"))
    subtitle_path = sub_candidates[0] if sub_candidates else None
    heatmap = list(info.get("heatmap") or [])

    # For live VODs with no heatmap and no subtitles, fetch top comments to find viewer timestamps.
    comments: list[dict[str, Any]] = []
    if not heatmap and subtitle_path is None:
        try:
            cmt_opts = {
                "quiet": True,
                "no_warnings": True,
                "skip_download": True,
                "getcomments": True,
                "extractor_args": {"youtube": {"max_comments": ["60", "all", "0", "0"]}},
            }
            with yt_dlp.YoutubeDL(cmt_opts) as ydl:
                cmt_info = ydl.extract_info(video_url, download=False)
            comments = list(cmt_info.get("comments") or [])
        except Exception as exc:
            logger.debug("Comment fetch skipped for %s: %s", video_id, exc)

    return DownloadedVideo(
        video_id=video_id,
        title=str(info.get("title") or video_id),
        webpage_url=str(info.get("webpage_url") or video_url),
        duration=float(info.get("duration") or 0),
        creator=creator,
        video_path=None,          # not downloaded yet
        subtitle_path=subtitle_path,
        heatmap=heatmap,
        comments=comments,
    )


def _download_single_range(
    video_url: str,
    out_stem: Path,
    start_sec: float,
    end_sec: float,
    settings: Settings,
    hook: Callable[[dict[str, Any]], None],
) -> Path:
    mp4_path = out_stem.with_suffix(".mp4")
    if mp4_path.exists():
        mp4_path.unlink()
    dl_opts = {
        **_base_ydl_opts(settings),
        "format": "bv*[height<=1080]+ba/bv*+ba/b[height<=1080]/b/best",
        "merge_output_format": "mp4",
        "outtmpl": f"{out_stem}.%(ext)s",
        "progress_hooks": [hook],
        "download_ranges": _make_download_range_func([(max(0.0, start_sec), end_sec)]),
        "force_keyframes_at_cuts": True,
    }
    _extract_with_fallback(video_url, dl_opts, download=True)
    if not mp4_path.exists():
        candidates = sorted(out_stem.parent.glob(f"{out_stem.name}*.mp4"))
        if not candidates:
            raise FileNotFoundError(f"Segment MP4 not found for {out_stem.name} in {out_stem.parent}")
        mp4_path = candidates[0]
    return mp4_path


def _concat_mp4_parts(part_paths: list[Path], dest_mp4: Path) -> None:
    """Concatenate multiple downloaded MP4 parts in exact order into one seamless MP4."""
    cmd = ["ffmpeg", "-y"]
    fc_parts: list[str] = []
    concat_in: list[str] = []
    for idx, p in enumerate(part_paths):
        cmd.extend(["-i", str(p)])
        fc_parts.append(f"[{idx}:v]setpts=PTS-STARTPTS[v{idx}];[{idx}:a]asetpts=PTS-STARTPTS[a{idx}]")
        concat_in.append(f"[v{idx}][a{idx}]")
    fc = ";".join(fc_parts) + f";{''.join(concat_in)}concat=n={len(part_paths)}:v=1:a=1[vout][aout]"
    cmd.extend(["-filter_complex", fc, "-map", "[vout]", "-map", "[aout]", "-c:v", "libx264", "-preset", "fast", "-crf", "15", "-c:a", "aac", "-b:a", "192k", str(dest_mp4)])
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def download_video_segments(
    video: DownloadedVideo,
    segments: list[tuple[float, float]] | list[list[tuple[float, float]]],
    settings: Settings,
    progress_hook: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[int, tuple[Path, float]]:
    """Download each highlight clip (single range or multi-part ranges) into its own MP4."""
    target_dir = settings.downloads_dir / video.video_id
    target_dir.mkdir(parents=True, exist_ok=True)

    PAD = 3.0
    result: dict[int, tuple[Path, float]] = {}

    def _hook(d: dict[str, Any]) -> None:
        if cancel_event and cancel_event.is_set():
            raise yt_dlp.utils.DownloadError("Generation cancelled")
        if progress_hook:
            progress_hook(d)

    for idx, item in enumerate(segments, start=1):
        if cancel_event and cancel_event.is_set():
            raise RuntimeError("Generation cancelled")

        seg_stem = target_dir / f"{video.video_id}_seg_{idx}"
        seg_path = seg_stem.with_suffix(".mp4")

        if isinstance(item, list):
            # Download each marked part separately and stitch them in order.
            part_paths: list[Path] = []
            try:
                for p_idx, (ps, pe) in enumerate(item, start=1):
                    if cancel_event and cancel_event.is_set():
                        raise RuntimeError("Generation cancelled")
                    part_stem = target_dir / f"{video.video_id}_seg_{idx}_p{p_idx}"
                    logger.info("Downloading clip %d part %d/%d (%.1fs -> %.1fs)", idx, p_idx, len(item), float(ps), float(pe))
                    part_paths.append(
                        _download_single_range(video.webpage_url, part_stem, float(ps), float(pe), settings, _hook)
                    )
                if len(part_paths) == 1:
                    if seg_path.exists():
                        seg_path.unlink()
                    part_paths[0].rename(seg_path)
                else:
                    if seg_path.exists():
                        seg_path.unlink()
                    _concat_mp4_parts(part_paths, seg_path)
            finally:
                for p in part_paths:
                    if p.exists() and p != seg_path:
                        p.unlink(missing_ok=True)
            result[idx] = (seg_path, 0.0)
        else:
            s, e = item
            pad_start = max(0.0, float(s) - PAD)
            pad_end = float(e) + PAD
            local_offset = round(float(s) - pad_start, 3)
            logger.info("Downloading segment %d/%d for %s (%.1fs -> %.1fs)", idx, len(segments), video.video_id, pad_start, pad_end)
            seg_path = _download_single_range(video.webpage_url, seg_stem, pad_start, pad_end, settings, _hook)
            result[idx] = (seg_path, local_offset)

    video.segment_sources = result
    if 1 in result:
        video.video_path = result[1][0]
    return result


def _make_download_range_func(ranges: list[tuple[float, float]]):
    """Return a yt-dlp download_ranges callable for the given (start, end) pairs."""
    try:
        from yt_dlp.utils import download_range_func
        return download_range_func(None, list(ranges))
    except Exception:
        # Fallback: return None so yt-dlp downloads the full video (graceful degradation).
        logger.warning("download_range_func unavailable; falling back to full download")
        return None


def inspect_and_download(
    video_url: str,
    creator: CreatorConfig,
    settings: Settings,
    state: StateStore,
    force: bool = False,
    progress_hook: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> DownloadedVideo | None:
    """Legacy full-video download (kept for backward compatibility and fallback).

    Prefer probe_video_metadata() + download_video_segments() for new flows.
    """
    probe_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "extractor_args": {"youtube": {"player_client": ["android"]}},
    }
    try:
        with yt_dlp.YoutubeDL(probe_opts) as ydl:
            info = ydl.extract_info(video_url, download=False)
    except yt_dlp.utils.DownloadError:
        with yt_dlp.YoutubeDL({**_base_ydl_opts(settings), "skip_download": True}) as ydl:
            info = ydl.extract_info(video_url, download=False)

    video_id = str(info["id"])
    if not force and state.is_processed(video_id):
        logger.info("Skipping %s (already processed)", video_id)
        return None

    eligible, reason = is_eligible_video(info, creator, settings, ignore_age=force)
    if not eligible:
        logger.info("Skipping %s (%s): %s", video_id, info.get("title"), reason)
        state.mark_processed(video_id, creator.name, f"skipped:{reason}")
        return None

    target_dir = settings.downloads_dir / video_id
    target_dir.mkdir(parents=True, exist_ok=True)
    outtmpl = str(target_dir / "%(id)s.%(ext)s")

    def _hook(d: dict[str, Any]) -> None:
        if cancel_event and cancel_event.is_set():
            raise yt_dlp.utils.DownloadError("Generation cancelled")
        if progress_hook:
            progress_hook(d)

    dl_opts = {
        **_base_ydl_opts(settings),
        "format": "bv*[height<=1080]+ba/bv*+ba/b[height<=1080]/b/best",
        "merge_output_format": "mp4",
        "outtmpl": outtmpl,
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": ["en", "hi", "en-IN", "en-orig"],
        "subtitlesformat": "srt/vtt",
        "progress_hooks": [_hook],
    }
    dl_info = _extract_with_fallback(video_url, dl_opts, download=True)

    video_path = target_dir / f"{video_id}.mp4"
    if not video_path.exists():
        mp4s = list(target_dir.glob("*.mp4"))
        if not mp4s:
            raise FileNotFoundError(f"Downloaded MP4 not found in {target_dir}")
        video_path = mp4s[0]

    sub_candidates = list(target_dir.glob(f"{video_id}*.srt")) + list(target_dir.glob(f"{video_id}*.vtt"))
    subtitle_path = sub_candidates[0] if sub_candidates else None

    return DownloadedVideo(
        video_id=video_id,
        title=str(dl_info.get("title") or video_id),
        webpage_url=str(dl_info.get("webpage_url") or video_url),
        duration=float(dl_info.get("duration") or 0),
        creator=creator,
        video_path=video_path,
        subtitle_path=subtitle_path,
        heatmap=list(dl_info.get("heatmap") or []),
    )
