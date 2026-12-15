"""FastAPI web server and REST API for the YouTube Auto-Clipper Studio UI."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
from typing import Any, Callable
import uuid

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import CreatorConfig, ROOT_DIR, load_settings
from src.editor import render_clip
from src.highlights import HighlightSegment, parse_custom_timestamps, select_highlights
from src.monitor import (
    DownloadedVideo,
    download_video_segments,
    fetch_recent_video_urls,
    inspect_and_download,
    inspect_stream,
    probe_video_metadata,
    search_trending_videos,
)
from src.state import StateStore
from src.uploader import (
    build_clip_metadata,
    fetch_video_statistics,
    get_auth_status,
    login_youtube,
    logout_youtube,
    upload_clip_file,
)

logger = logging.getLogger("clipping.web")

WEB_DIR = ROOT_DIR / "web"

app = FastAPI(title="YT Auto-Clipper Studio")


@dataclass
class GenerationJob:
    """Tracks an asynchronous clip generation job with cancellation & timing."""

    job_id: str
    status: str = "running"
    stage: str = "Starting..."
    started_at: float = field(default_factory=time.monotonic)
    finished_at: float | None = None
    generated: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    active_proc: subprocess.Popen | None = None

    def elapsed_seconds(self) -> float:
        end = self.finished_at if self.finished_at is not None else time.monotonic()
        return round(max(0.0, end - self.started_at), 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "status": self.status,
            "stage": self.stage,
            "elapsed_seconds": self.elapsed_seconds(),
            "generated": self.generated,
            "error": self.error,
        }


_JOBS: dict[str, GenerationJob] = {}
_JOBS_FILE = ROOT_DIR / "state" / "jobs.json"


def _load_persisted_jobs() -> None:
    if not _JOBS_FILE.exists():
        return
    try:
        items = json.loads(_JOBS_FILE.read_text(encoding="utf-8"))
        for item in items[-30:]:
            jid = str(item.get("job_id") or "")
            if not jid:
                continue
            status = item.get("status", "error")
            error = item.get("error")
            if status == "running":
                status = "error"
                error = "Interrupted by server restart"
            job = GenerationJob(
                job_id=jid,
                status=status,
                stage=str(item.get("stage") or ""),
                generated=list(item.get("generated") or []),
                error=error,
            )
            elapsed = float(item.get("elapsed_seconds") or 0.0)
            job.finished_at = job.started_at + elapsed
            _JOBS[jid] = job
    except Exception as exc:
        logger.debug("Could not load persisted jobs: %s", exc)


def _save_persisted_jobs() -> None:
    try:
        _JOBS_FILE.parent.mkdir(parents=True, exist_ok=True)
        recent = [j.to_dict() for j in list(_JOBS.values())[-30:]]
        _JOBS_FILE.write_text(json.dumps(recent, indent=2), encoding="utf-8")
    except Exception as exc:
        logger.debug("Could not save persisted jobs: %s", exc)


_load_persisted_jobs()

_initial_settings = load_settings()
_initial_settings.output_dir.mkdir(parents=True, exist_ok=True)
_initial_settings.downloads_dir.mkdir(parents=True, exist_ok=True)
app.mount("/media", StaticFiles(directory=str(_initial_settings.output_dir)), name="media")
app.mount("/downloads-media", StaticFiles(directory=str(_initial_settings.downloads_dir)), name="downloads_media")


class TrendingFetchRequest(BaseModel):
    """Request payload for fetching trending videos."""

    queries: list[str] = Field(default_factory=list)
    results_per_query: int = 8
    max_videos: int = 9
    sort_by_date: bool = True


class GenerateClipRequest(BaseModel):
    """Request payload for generating Short clips from a source video."""

    video_url: str
    channel_name: str = "Trending Creator"
    max_clips: int = 3
    layout_mode: str | None = None
    webcam_corner: str | None = None
    music_track: str | None = None
    timestamps: str = ""
    custom_hook: str = ""
    custom_segments: list[dict[str, Any]] | None = None


class GenerateDownloadClipRequest(BaseModel):
    """Request payload for clipping an already-downloaded video in downloads/."""

    rel_path: str
    title: str = ""
    creator_name: str = "Creator"
    max_clips: int = 3
    layout_mode: str | None = None
    webcam_corner: str | None = None
    music_track: str | None = None
    custom_segments: list[dict[str, Any]] | None = None


class UploadClipItem(BaseModel):
    """Single selected clip to upload or schedule."""

    clip_rel_path: str
    title: str
    description: str
    tags: list[str] = Field(default_factory=lambda: ["Shorts", "IGC", "Gaming"])
    category_id: str = "20"
    privacy_status: str = "public"
    publish_at: str | None = None


class UploadBatchRequest(BaseModel):
    """Batch upload/schedule request."""

    items: list[UploadClipItem]


class CookiesConfigRequest(BaseModel):
    """Save Netscape cookies.txt content or browser cookie source."""

    cookies_txt: str | None = None
    cookies_from_browser: str | None = None


class StudioSettingsRequest(BaseModel):
    """Update editable Studio settings in config/settings.json."""

    clip_min_seconds: int = 35
    clip_max_seconds: int = 50
    channel_watermark: str = "@jango_playz"
    music_volume: float = 0.12
    burn_subtitles: bool = True
    use_whisper_captions: bool = True
    burn_title_caption: bool = True
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = ""


class DeleteClipRequest(BaseModel):
    """Delete a generated clip (and optionally its downloaded source folder)."""

    clip_rel_path: str
    delete_source: bool = True


def _normalize_publish_at(raw_dt: str | None) -> str | None:
    if not raw_dt or not raw_dt.strip():
        return None
    cleaned = raw_dt.strip()
    dt = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.astimezone()
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@app.get("/")
def serve_index() -> FileResponse:
    """Serve the single-page Studio UI."""
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/settings/defaults")
def get_default_settings() -> dict[str, Any]:
    """Return default queries and upload settings for the UI."""
    settings = load_settings()
    return {
        "queries": settings.trending_queries,
        "privacy_status": settings.youtube_privacy_status,
        "max_video_age_days": settings.max_video_age_days,
        "has_cookies_file": settings.cookies_file.exists(),
        "cookies_from_browser": settings.yt_dlp_cookies_from_browser,
        "clip_min_seconds": settings.clip_min_seconds,
        "clip_max_seconds": settings.clip_max_seconds,
        "channel_watermark": settings.channel_watermark,
        "music_volume": settings.music_volume,
        "burn_subtitles": settings.burn_subtitles,
        "use_whisper_captions": settings.use_whisper_captions,
        "burn_title_caption": settings.burn_title_caption,
        "ollama_url": settings.ollama_url,
        "ollama_model": settings.ollama_model,
    }


@app.post("/api/settings")
def update_studio_settings(req: StudioSettingsRequest) -> dict[str, Any]:
    """Persist Studio settings to config/settings.json."""
    settings_path = ROOT_DIR / "config" / "settings.json"
    data = json.loads(settings_path.read_text(encoding="utf-8"))
    min_s = max(10, min(req.clip_min_seconds, 58))
    max_s = max(min_s + 2, min(req.clip_max_seconds, 60))
    data["clip_min_seconds"] = min_s
    data["clip_max_seconds"] = max_s
    data["channel_watermark"] = req.channel_watermark.strip()
    data["music_volume"] = round(max(0.01, min(req.music_volume, 1.0)), 2)
    data["burn_subtitles"] = bool(req.burn_subtitles)
    data["use_whisper_captions"] = bool(req.use_whisper_captions)
    data["burn_title_caption"] = bool(req.burn_title_caption)
    data["ollama_url"] = req.ollama_url.strip() or "http://127.0.0.1:11434"
    data["ollama_model"] = req.ollama_model.strip()
    settings_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return get_default_settings()


@app.post("/api/settings/cookies")
def save_cookies_settings(req: CookiesConfigRequest) -> dict[str, Any]:
    """Save exported youtube_cookies.txt or update yt_dlp_cookies_from_browser."""
    settings = load_settings()
    if req.cookies_txt is not None:
        content = req.cookies_txt.strip()
        if content:
            settings.cookies_file.parent.mkdir(parents=True, exist_ok=True)
            settings.cookies_file.write_text(content + "\n", encoding="utf-8")
        elif settings.cookies_file.exists():
            settings.cookies_file.unlink()

    if req.cookies_from_browser is not None:
        settings_path = ROOT_DIR / "config" / "settings.json"
        data = json.loads(settings_path.read_text(encoding="utf-8"))
        data["yt_dlp_cookies_from_browser"] = req.cookies_from_browser.strip()
        settings_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    updated = load_settings()
    return {
        "has_cookies_file": updated.cookies_file.exists(),
        "cookies_from_browser": updated.yt_dlp_cookies_from_browser,
    }


class WatchlistCreatorRequest(BaseModel):
    """Add or update a creator in config/creators.json."""

    name: str
    channel_url: str
    enabled: bool = True
    max_clips_per_video: int = 2


@app.get("/api/watchlist")
def get_watchlist() -> dict[str, Any]:
    """Return configured watchlist creators from config/creators.json."""
    path = ROOT_DIR / "config" / "creators.json"
    if not path.exists():
        return {"creators": []}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {"creators": data.get("creators", [])}


@app.post("/api/watchlist")
def save_watchlist_creator(req: WatchlistCreatorRequest) -> dict[str, Any]:
    """Add or update a creator in the watchlist."""
    path = ROOT_DIR / "config" / "creators.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"creators": []}
    creators = list(data.get("creators", []))
    url = req.channel_url.strip()
    updated = False
    for c in creators:
        if c.get("channel_url") == url or c.get("name") == req.name.strip():
            c["name"] = req.name.strip()
            c["channel_url"] = url
            c["enabled"] = req.enabled
            c["max_clips_per_video"] = max(1, min(req.max_clips_per_video, 10))
            updated = True
            break
    if not updated:
        creators.append(
            {
                "name": req.name.strip(),
                "channel_url": url,
                "enabled": req.enabled,
                "permission_type": "studio_watchlist",
                "require_creative_commons": False,
                "permission_notes": "Added via Studio UI watchlist.",
                "attribution_template": "Original creator: {creator} | Full video: {url}",
                "max_clips_per_video": max(1, min(req.max_clips_per_video, 10)),
            }
        )
    path.write_text(json.dumps({"creators": creators}, indent=2) + "\n", encoding="utf-8")
    return {"creators": creators}


@app.post("/api/watchlist/scan")
def scan_watchlist() -> dict[str, Any]:
    """Fetch recent videos from enabled watchlist creators."""
    settings = load_settings()
    path = ROOT_DIR / "config" / "creators.json"
    if not path.exists():
        return {"videos": []}
    data = json.loads(path.read_text(encoding="utf-8"))
    videos: list[dict[str, Any]] = []
    for item in data.get("creators", []):
        if not item.get("enabled"):
            continue
        creator = CreatorConfig(**item)
        try:
            urls = fetch_recent_video_urls(creator, settings.lookback_videos)
            for u in urls:
                vid = u.split("v=")[-1].split("&")[0]
                videos.append(
                    {
                        "id": vid,
                        "url": u,
                        "channel": creator.name,
                        "view_count": 0,
                        "title": f"Latest from {creator.name} ({vid})",
                        "thumbnail_url": f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg",
                    }
                )
        except Exception as exc:
            logger.warning("Watchlist scan failed for %s: %s", creator.name, exc)
    return {"videos": videos}


@app.get("/api/auth/status")
def auth_status() -> dict[str, Any]:
    """Check whether the user is signed in with a YouTube account."""
    return get_auth_status(load_settings())


@app.post("/api/auth/login")
def auth_login() -> dict[str, Any]:
    """Trigger Google OAuth login in the local browser."""
    settings = load_settings()
    try:
        return login_youtube(settings)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"OAuth login failed: {exc}") from exc


@app.post("/api/auth/logout")
def auth_logout() -> dict[str, bool]:
    """Sign out of the connected YouTube account."""
    logout_youtube(load_settings())
    return {"ok": True}


@app.post("/api/trending/fetch")
def fetch_trending(req: TrendingFetchRequest) -> dict[str, Any]:
    """Search YouTube for recent trending videos matching queries."""
    settings = load_settings()
    queries = [q.strip() for q in req.queries if q.strip()] or settings.trending_queries
    try:
        hits = search_trending_videos(
            queries=queries,
            results_per_query=req.results_per_query,
            max_videos=req.max_videos,
            sort_by_date=req.sort_by_date,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Search failed: {exc}") from exc

    for hit in hits:
        hit["thumbnail_url"] = f"https://i.ytimg.com/vi/{hit['id']}/hqdefault.jpg"
    return {"videos": hits}


@app.get("/api/clips")
def list_generated_clips() -> dict[str, Any]:
    """List all rendered clips in output/ with their metadata."""
    settings = load_settings()
    clips: list[dict[str, Any]] = []
    if not settings.output_dir.exists():
        return {"clips": clips}

    for mp4 in sorted(settings.output_dir.glob("*/*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True):
        meta_path = mp4.with_suffix(".json")
        meta: dict[str, Any] = {}
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        rel = mp4.relative_to(settings.output_dir).as_posix()
        clips.append(
            {
                "clip_rel_path": rel,
                "media_url": f"/media/{rel}",
                "title": meta.get("title", mp4.stem),
                "description": meta.get("description", ""),
                "tags": meta.get("tags", ["Shorts", "IGC", "Gaming"]),
                "category_id": meta.get("categoryId", "20"),
                "uploaded_id": meta.get("uploaded_id"),
                "publish_at": meta.get("publish_at"),
            }
        )
    return {"clips": clips}


@app.get("/api/clips/analytics")
def get_clips_analytics() -> dict[str, Any]:
    """Fetch live YouTube views/likes/comments for uploaded clips."""
    settings = load_settings()
    if not settings.output_dir.exists():
        return {"stats": {}}
    uploaded_ids: list[str] = []
    for meta_path in settings.output_dir.glob("*/*.json"):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("uploaded_id"):
                uploaded_ids.append(str(meta["uploaded_id"]))
        except Exception:
            continue
    return {"stats": fetch_video_statistics(uploaded_ids, settings)}


def _probe_local_duration(video_path: Path) -> float:
    """Return video duration in seconds using ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(proc.stdout.strip() or 0.0)


def _resolve_music_choice(settings, music_track: str | None) -> Path | None:
    if music_track == "none":
        settings.music_enabled = False
        return None
    if music_track and music_track != "auto":
        candidate = (settings.music_dir / Path(music_track).name).resolve()
        if candidate.exists():
            return candidate
    return None


@app.get("/api/music")
def list_music_tracks() -> dict[str, Any]:
    """List copyright-free background music tracks in music/."""
    settings = load_settings()
    settings.music_dir.mkdir(parents=True, exist_ok=True)
    exts = {".mp3", ".wav", ".m4a", ".ogg", ".aac"}
    tracks = [
        p.name
        for p in sorted(settings.music_dir.iterdir())
        if p.is_file() and p.suffix.lower() in exts
    ]
    return {"tracks": tracks, "music_volume": settings.music_volume}


@app.post("/api/music/upload")
async def upload_music_track(file: UploadFile = File(...)) -> dict[str, Any]:
    """Upload a copyright-free audio track into music/."""
    settings = load_settings()
    settings.music_dir.mkdir(parents=True, exist_ok=True)
    raw_name = Path(file.filename or "track.mp3").name
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_name)
    dest = settings.music_dir / safe_name
    with dest.open("wb") as out_f:
        while chunk := await file.read(1024 * 1024):
            out_f.write(chunk)
    return {"uploaded": safe_name}


def _render_and_save_clips(
    video: DownloadedVideo,
    settings,
    state: StateStore,
    job: GenerationJob | None = None,
    music_path: Path | None = None,
    segments=None,
    custom_hook: str | None = None,
) -> list[dict[str, Any]]:
    """Select highlights (if not pre-computed), render 9:16 Shorts, write metadata, and record state."""
    if segments is None:
        if job:
            job.stage = "Selecting highlights..."
        segments = select_highlights(video, settings)
    if not segments:
        state.mark_processed(video.video_id, video.creator.name, "skipped:no_highlights")
        raise ValueError("No highlight segments found for this video.")

    created: list[dict[str, Any]] = []
    total = len(segments)
    for idx, seg in enumerate(segments, start=1):
        if job and job.cancel_event.is_set():
            raise RuntimeError("Generation cancelled")
        if job:
            job.stage = f"Rendering clip {idx}/{total}..."
        clip_path = render_clip(
            video,
            seg,
            idx,
            settings,
            cancel_event=job.cancel_event if job else None,
            on_process=(lambda p: setattr(job, "active_proc", p)) if job else None,
            music_path=music_path,
            custom_hook=custom_hook,
        )
        hook_file = clip_path.with_name(f"{clip_path.stem}_hook.txt")
        hook_title = (
            custom_hook
            or (
                " ".join(hook_file.read_text(encoding="utf-8").split())
                if hook_file.exists()
                else None
            )
        )
        meta = build_clip_metadata(video, idx, hook_title=hook_title)
        clip_path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        rel = clip_path.relative_to(settings.output_dir).as_posix()
        created.append(
            {
                "clip_rel_path": rel,
                "media_url": f"/media/{rel}",
                "title": meta["title"],
                "description": meta["description"],
                "tags": meta["tags"],
                "category_id": meta["categoryId"],
            }
        )

    state.mark_processed(video.video_id, video.creator.name, "clipped", [c["clip_rel_path"] for c in created])
    return created


def _start_job(worker: Callable[[GenerationJob], list[dict[str, Any]]]) -> dict[str, Any]:
    job_id = uuid.uuid4().hex[:12]
    job = GenerationJob(job_id=job_id)
    _JOBS[job_id] = job

    def _run() -> None:
        try:
            job.generated = worker(job)
            job.status = "cancelled" if job.cancel_event.is_set() else "done"
            job.stage = "Cancelled" if job.status == "cancelled" else f"Completed {len(job.generated)} clip(s)"
        except Exception as exc:
            if job.cancel_event.is_set():
                job.status = "cancelled"
                job.stage = "Cancelled"
            else:
                job.status = "error"
                job.error = str(exc)
                job.stage = "Failed"
        finally:
            job.active_proc = None
            job.finished_at = time.monotonic()
            _save_persisted_jobs()

    _save_persisted_jobs()
    threading.Thread(target=_run, daemon=True).start()
    return job.to_dict()


@app.get("/api/jobs")
def list_jobs() -> dict[str, Any]:
    """Return recent generation job history."""
    return {"jobs": [j.to_dict() for j in reversed(list(_JOBS.values())[-20:])]}


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str) -> dict[str, Any]:
    """Return live progress, stage, and elapsed time for a generation job."""
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job.to_dict()


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict[str, Any]:
    """Cancel a running generation job and terminate its active ffmpeg process."""
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    job.cancel_event.set()
    proc = job.active_proc
    if proc and proc.poll() is None:
        proc.terminate()
    return job.to_dict()


def _parse_custom_segments(items: list[dict[str, Any]], duration: float) -> list[HighlightSegment]:
    segments: list[HighlightSegment] = []
    for item in items:
        raw_parts = item.get("parts") or []
        parts: list[tuple[float, float]] = []
        for p in raw_parts:
            ps = max(0.0, float(p.get("start", 0)))
            pe_raw = float(p.get("end", 0))
            pe = min(duration, pe_raw) if duration > 0 else pe_raw
            if pe - ps >= 1.5:
                parts.append((round(ps, 2), round(pe, 2)))

        if len(parts) >= 2:
            total_dur = round(sum(pe - ps for ps, pe in parts), 2)
            if total_dur >= 3.0:
                segments.append(
                    HighlightSegment(
                        start=parts[0][0],
                        end=round(parts[0][0] + total_dur, 2),
                        score=1.0,
                        reason=str(item.get("reason") or "manual_multi"),
                        hook=str(item.get("hook") or "").strip(),
                        parts=parts,
                    )
                )
            continue

        s = parts[0][0] if parts else max(0.0, float(item.get("start", 0)))
        raw_e = parts[0][1] if parts else float(item.get("end", 0))
        e = min(duration, raw_e) if duration > 0 else raw_e
        if e - s >= 3.0:
            segments.append(
                HighlightSegment(
                    start=round(s, 2),
                    end=round(e, 2),
                    score=1.0,
                    reason=str(item.get("reason") or "manual"),
                    hook=str(item.get("hook") or "").strip(),
                )
            )
    return segments


def _apply_layout_overrides(settings, layout_mode: str | None, webcam_corner: str | None) -> None:
    if layout_mode in ("black_bar", "blur_bg", "webcam_top", "face_track", "center_crop"):
        settings.layout_mode = layout_mode
    if webcam_corner and (
        webcam_corner in ("top_left", "top_right", "bottom_left", "bottom_right")
        or webcam_corner.startswith("custom:")
    ):
        settings.webcam_corner = webcam_corner


@app.post("/api/clips/preview")
def preview_clip_moments(req: GenerateClipRequest) -> dict[str, Any]:
    """Fast metadata probe + highlight selection (no video download) for pre-render review."""
    settings = load_settings()
    state = StateStore(settings.state_file)
    creator = CreatorConfig(
        name=req.channel_name or "Trending Creator",
        channel_url=req.video_url,
        enabled=True,
        permission_type="studio_ui_selection",
        require_creative_commons=settings.trending_require_creative_commons,
        max_clips_per_video=max(1, min(req.max_clips, 10)),
    )
    video = probe_video_metadata(req.video_url, creator, settings, state, force=True)
    if not video:
        raise HTTPException(status_code=400, detail="Video was skipped (live, too short/long, or outside age limit).")

    if req.timestamps.strip():
        target_len = min(settings.clip_max_seconds, max(settings.clip_min_seconds, 42))
        segments = parse_custom_timestamps(req.timestamps, video.duration, target_len=target_len)
    else:
        segments = select_highlights(video, settings)

    return {
        "video_id": video.video_id,
        "title": video.title,
        "duration": video.duration,
        "segments": [
            {
                "start": seg.start,
                "end": seg.end,
                "reason": seg.reason,
                "hook": req.custom_hook.strip() or seg.hook,
            }
            for seg in segments
        ],
    }


@app.post("/api/clips/generate")
def generate_clips(req: GenerateClipRequest) -> dict[str, Any]:
    """Start async clip generation from a YouTube URL."""
    settings = load_settings()
    _apply_layout_overrides(settings, req.layout_mode, req.webcam_corner)
    music_path = _resolve_music_choice(settings, req.music_track)
    state = StateStore(settings.state_file)
    creator = CreatorConfig(
        name=req.channel_name or "Trending Creator",
        channel_url=req.video_url,
        enabled=True,
        permission_type="studio_ui_selection",
        require_creative_commons=settings.trending_require_creative_commons,
        max_clips_per_video=max(1, min(req.max_clips, 10)),
    )

    def _work(job: GenerationJob) -> list[dict[str, Any]]:
        def _on_progress(d: dict[str, Any]) -> None:
            if d.get("status") == "downloading":
                pct = (d.get("_percent_str") or "").strip()
                spd = (d.get("_speed_str") or "").strip()
                eta = (d.get("_eta_str") or "").strip()
                parts = [p for p in (pct, spd, f"ETA {eta}" if eta else "") if p]
                job.stage = "Downloading: " + " • ".join(parts) if parts else "Downloading segments..."
            elif d.get("status") == "finished":
                job.stage = "Segments downloaded, preparing clips..."

        # ── Phase 1: fast metadata probe (no video bytes downloaded) ──────────
        job.stage = "Fetching video info..."
        video = probe_video_metadata(req.video_url, creator, settings, state, force=True)
        if not video:
            raise ValueError("Video was skipped (live, too short/long, or outside age limit).")

        # ── Phase 2: select highlights (custom segments, timestamps, or AI/heatmap/comments) ──
        if req.custom_segments:
            job.stage = "Using selected moments..."
            segments = _parse_custom_segments(req.custom_segments, video.duration)
            if not segments:
                raise ValueError("No valid segments selected.")
        elif req.timestamps.strip():
            job.stage = "Using custom timestamps..."
            target_len = min(settings.clip_max_seconds, max(settings.clip_min_seconds, 42))
            segments = parse_custom_timestamps(req.timestamps, video.duration, target_len=target_len)
            if not segments:
                raise ValueError("Invalid timestamps format. Use e.g. 3:11:58 or 12:30-13:10")
        else:
            job.stage = "Selecting highlights..."
            segments = select_highlights(video, settings)
            if not segments:
                state.mark_processed(video.video_id, video.creator.name, "skipped:no_highlights")
                raise ValueError("No highlight segments found for this video.")

        # ── Phase 3: download ONLY the needed time ranges (~45s each) ─────────
        if job.cancel_event.is_set():
            raise RuntimeError("Generation cancelled")
        job.stage = f"Downloading {len(segments)} clip segment(s)..."
        ranges = [seg.parts if getattr(seg, "parts", None) else (seg.start, seg.end) for seg in segments]
        video.segment_sources = download_video_segments(
            video,
            ranges,
            settings,
            progress_hook=_on_progress,
            cancel_event=job.cancel_event,
        )

        # ── Phase 4: render, caption, mix music ───────────────────────────────
        try:
            return _render_and_save_clips(
                video,
                settings,
                state,
                job=job,
                music_path=music_path,
                segments=segments,
                custom_hook=req.custom_hook.strip() or None,
            )
        finally:
            # Auto-clean temporary segment MP4s so downloads/ doesn't fill disk.
            for seg_path, _ in (video.segment_sources or {}).values():
                try:
                    if seg_path.exists():
                        seg_path.unlink()
                except OSError:
                    pass
            dl_dir = settings.downloads_dir / video.video_id
            if dl_dir.exists() and not any(dl_dir.iterdir()):
                dl_dir.rmdir()

    return _start_job(_work)


@app.get("/api/downloads")
def list_downloaded_videos() -> dict[str, Any]:
    """List video files currently stored in downloads/."""
    settings = load_settings()
    if not settings.downloads_dir.exists():
        return {"files": []}

    video_exts = {".mp4", ".mkv", ".webm", ".mov"}
    files: list[dict[str, Any]] = []
    for p in sorted(settings.downloads_dir.rglob("*"), key=lambda x: x.stat().st_mtime, reverse=True):
        if p.is_file() and p.suffix.lower() in video_exts:
            rel = p.relative_to(settings.downloads_dir).as_posix()
            files.append(
                {
                    "rel_path": rel,
                    "name": p.name,
                    "video_id": p.parent.name if p.parent != settings.downloads_dir else p.stem,
                    "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                }
            )
    return {"files": files}


@app.post("/api/clips/generate-from-downloads")
def generate_from_downloads(req: GenerateDownloadClipRequest) -> dict[str, Any]:
    """Generate Short clips from a video already saved in downloads/."""
    settings = load_settings()
    _apply_layout_overrides(settings, req.layout_mode, req.webcam_corner)
    dl_root = settings.downloads_dir.resolve()
    video_path = (dl_root / req.rel_path).resolve()
    if not str(video_path).startswith(str(dl_root)) or not video_path.exists():
        raise HTTPException(status_code=404, detail="Downloaded video file not found.")

    state = StateStore(settings.state_file)
    video_id = video_path.stem
    sub_candidates = list(video_path.parent.glob(f"{video_id}*.srt")) + list(
        video_path.parent.glob(f"{video_id}*.vtt")
    )
    duration = _probe_local_duration(video_path)
    music_path = _resolve_music_choice(settings, req.music_track)
    creator = CreatorConfig(
        name=req.creator_name.strip() or "Creator",
        channel_url="",
        enabled=True,
        permission_type="local_downloads",
        max_clips_per_video=max(1, min(req.max_clips, 10)),
    )
    video = DownloadedVideo(
        video_id=video_id,
        title=req.title.strip() or video_path.stem,
        webpage_url="",
        duration=duration,
        creator=creator,
        video_path=video_path,
        subtitle_path=sub_candidates[0] if sub_candidates else None,
        heatmap=[],
    )
    segments = (
        _parse_custom_segments(json.loads(custom_segments_json), duration)
        if custom_segments_json.strip()
        else None
    )

    def _work(job: GenerationJob) -> list[dict[str, Any]]:
        return _render_and_save_clips(video, settings, state, job=job, music_path=music_path, segments=segments)

    return _start_job(_work)


@app.post("/api/clips/generate-from-upload")
async def generate_from_local_upload(
    file: UploadFile = File(...),
    title: str = Form(""),
    creator_name: str = Form("Local Creator"),
    max_clips: int = Form(3),
    layout_mode: str = Form(""),
    webcam_corner: str = Form(""),
    music_track: str = Form(""),
    custom_segments_json: str = Form(""),
) -> dict[str, Any]:
    """Upload a video from the user's local PC and generate Short clips."""
    settings = load_settings()
    _apply_layout_overrides(settings, layout_mode or None, webcam_corner or None)
    music_path = _resolve_music_choice(settings, music_track or None)
    raw_name = Path(file.filename or "local_video.mp4").name
    safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(raw_name).stem).strip("_") or "local_video"
    video_id = f"local_{safe_stem}"
    dest_dir = settings.downloads_dir / video_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / raw_name

    with dest_path.open("wb") as out_f:
        while chunk := await file.read(1024 * 1024):
            out_f.write(chunk)

    state = StateStore(settings.state_file)
    duration = _probe_local_duration(dest_path)
    creator = CreatorConfig(
        name=creator_name.strip() or "Local Creator",
        channel_url="",
        enabled=True,
        permission_type="local_file",
        max_clips_per_video=max(1, min(max_clips, 10)),
    )
    video = DownloadedVideo(
        video_id=video_id,
        title=title.strip() or Path(raw_name).stem,
        webpage_url="",
        duration=duration,
        creator=creator,
        video_path=dest_path,
        subtitle_path=None,
        heatmap=[],
    )
    segments = (
        _parse_custom_segments(json.loads(custom_segments_json), duration)
        if custom_segments_json.strip()
        else None
    )

    def _work(job: GenerationJob) -> list[dict[str, Any]]:
        return _render_and_save_clips(video, settings, state, job=job, music_path=music_path, segments=segments)

    return _start_job(_work)


@app.post("/api/clips/upload")
def upload_selected_clips(req: UploadBatchRequest) -> dict[str, Any]:
    """Upload or schedule-upload selected clips to the connected YouTube channel."""
    settings = load_settings()
    auth = get_auth_status(settings)
    if not auth.get("authenticated"):
        raise HTTPException(status_code=401, detail="Please sign in with your YouTube account first.")

    results: list[dict[str, Any]] = []
    for item in req.items:
        clip_path = (settings.output_dir / item.clip_rel_path).resolve()
        if not str(clip_path).startswith(str(settings.output_dir.resolve())) or not clip_path.exists():
            results.append({"clip_rel_path": item.clip_rel_path, "status": "error", "error": "Clip file not found"})
            continue

        try:
            publish_at_utc = _normalize_publish_at(item.publish_at)
            video_id = upload_clip_file(
                clip_path=clip_path,
                title=item.title,
                description=item.description,
                tags=item.tags,
                category_id=item.category_id,
                privacy_status=item.privacy_status,
                settings=settings,
                publish_at=publish_at_utc,
            )
            meta_path = clip_path.with_suffix(".json")
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
            meta.update(
                {
                    "title": item.title,
                    "description": item.description,
                    "uploaded_id": video_id,
                    "publish_at": publish_at_utc,
                }
            )
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            results.append(
                {
                    "clip_rel_path": item.clip_rel_path,
                    "status": "scheduled" if publish_at_utc else "uploaded",
                    "youtube_id": video_id,
                    "youtube_url": f"https://youtube.com/shorts/{video_id}",
                    "publish_at": publish_at_utc,
                }
            )
        except Exception as exc:
            results.append({"clip_rel_path": item.clip_rel_path, "status": "error", "error": str(exc)})

    return {"results": results}


def delete_local_clip(clip_rel_path: str, delete_source: bool, settings) -> dict[str, Any]:
    """Safely delete a rendered clip (.mp4/.json/.srt) and optionally its source download."""
    output_root = settings.output_dir.resolve()
    clip_path = (output_root / clip_rel_path).resolve()
    if not str(clip_path).startswith(str(output_root)) or clip_path == output_root:
        raise ValueError("Invalid clip path")

    video_id = clip_path.parent.name
    for ext in (".mp4", ".json", ".srt", ".ass"):
        target = clip_path.with_suffix(ext)
        if target.exists():
            target.unlink()

    if clip_path.parent.exists() and not any(clip_path.parent.iterdir()):
        clip_path.parent.rmdir()

    source_deleted = False
    if delete_source:
        dl_dir = (settings.downloads_dir / video_id).resolve()
        if str(dl_dir).startswith(str(settings.downloads_dir.resolve())) and dl_dir.exists():
            shutil.rmtree(dl_dir, ignore_errors=True)
            source_deleted = True

    return {"deleted": clip_rel_path, "source_deleted": source_deleted}


@app.post("/api/clips/delete")
def api_delete_clip(req: DeleteClipRequest) -> dict[str, Any]:
    """Delete a generated clip and optionally its downloaded source video."""
    settings = load_settings()
    try:
        return delete_local_clip(req.clip_rel_path, req.delete_source, settings)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/downloads/clear")
def api_clear_downloads() -> dict[str, Any]:
    """Delete all downloaded source videos in downloads/ to free disk space."""
    settings = load_settings()
    if not settings.downloads_dir.exists():
        return {"deleted_folders": 0, "freed_mb": 0.0}

    total_bytes = sum(f.stat().st_size for f in settings.downloads_dir.rglob("*") if f.is_file())
    deleted_folders = 0
    for child in list(settings.downloads_dir.iterdir()):
        if child.is_dir():
            shutil.rmtree(child, ignore_errors=True)
            deleted_folders += 1
        elif child.is_file():
            child.unlink()
            deleted_folders += 1

    return {"deleted_folders": deleted_folders, "freed_mb": round(total_bytes / (1024 * 1024), 2)}
