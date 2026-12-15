"""Configuration loading and validation."""

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


ROOT_DIR = Path(__file__).resolve().parent.parent


@dataclass
class CreatorConfig:
    """Represents a whitelisted creator who permits clipping."""

    name: str
    channel_url: str
    enabled: bool = True
    permission_type: str = "explicit_permission"
    require_creative_commons: bool = False
    permission_notes: str = ""
    attribution_template: str = "Original creator: {creator} | Full video: {url}"
    max_clips_per_video: int = 2


@dataclass
class Settings:
    """Global pipeline settings."""

    poll_interval_minutes: int = 60
    lookback_videos: int = 3
    min_source_duration_seconds: int = 120
    max_source_duration_seconds: int = 43200
    clip_min_seconds: int = 35
    clip_max_seconds: int = 50
    layout_mode: str = "black_bar"
    webcam_corner: str = "top_left"
    burn_subtitles: bool = True
    use_whisper_captions: bool = True
    whisper_model: str = "tiny"
    burn_title_caption: bool = False
    channel_watermark: str = "@jango_playz"
    stream_only_clipping: bool = False
    music_enabled: bool = True
    music_volume: float = 0.12
    upload_mode: str = "local_only"
    youtube_privacy_status: str = "private"
    trending_queries: list[str] = field(
        default_factory=lambda: [
            "gta 5 india funny moments",
            "bgmi clutch highlights",
            "free fire trending highlights",
            "gta 5 roleplay india highlights",
        ]
    )
    trending_results_per_query: int = 10
    trending_max_videos_per_run: int = 3
    max_video_age_days: int = 14
    trending_sort_by_date: bool = True
    trending_require_creative_commons: bool = False
    downloads_dir: Path = field(default_factory=lambda: ROOT_DIR / "downloads")
    output_dir: Path = field(default_factory=lambda: ROOT_DIR / "output")
    music_dir: Path = field(default_factory=lambda: ROOT_DIR / "music")
    state_file: Path = field(default_factory=lambda: ROOT_DIR / "state" / "processed.json")
    token_file: Path = field(default_factory=lambda: ROOT_DIR / "config" / "youtube_token.json")
    cookies_file: Path = field(default_factory=lambda: ROOT_DIR / "config" / "youtube_cookies.txt")
    yt_dlp_cookies_from_browser: str = ""
    client_secrets_file: Path = field(default_factory=lambda: ROOT_DIR / "config" / "client_secrets.json")
    openai_api_key: str = ""
    gemini_api_key: str = ""
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = ""


def _resolve_path(raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else ROOT_DIR / p


def load_settings(settings_path: Path | None = None) -> Settings:
    """Load global settings from JSON and environment variables."""
    load_dotenv(ROOT_DIR / ".env")
    path = settings_path or (ROOT_DIR / "config" / "settings.json")
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    paths = data.get("paths", {})
    trending = data.get("trending_search", {})

    return Settings(
        poll_interval_minutes=int(data.get("poll_interval_minutes", 60)),
        lookback_videos=int(data.get("lookback_videos", 3)),
        min_source_duration_seconds=int(data.get("min_source_duration_seconds", 120)),
        max_source_duration_seconds=int(data.get("max_source_duration_seconds", 43200)),
        clip_min_seconds=int(data.get("clip_min_seconds", 35)),
        clip_max_seconds=int(data.get("clip_max_seconds", 50)),
        layout_mode=str(data.get("layout_mode", "black_bar")),
        webcam_corner=str(data.get("webcam_corner", "top_left")),
        burn_subtitles=bool(data.get("burn_subtitles", True)),
        use_whisper_captions=bool(data.get("use_whisper_captions", True)),
        whisper_model=str(data.get("whisper_model", "tiny")),
        burn_title_caption=bool(data.get("burn_title_caption", False)),
        channel_watermark=str(data.get("channel_watermark", "@jango_playz")).strip(),
        stream_only_clipping=bool(data.get("stream_only_clipping", False)),
        music_enabled=bool(data.get("music_enabled", True)),
        music_volume=float(data.get("music_volume", 0.12)),
        upload_mode=str(data.get("upload_mode", "local_only")),
        youtube_privacy_status=str(data.get("youtube_privacy_status", "private")),
        trending_queries=list(
            trending.get(
                "queries",
                [
                    "gta 5 india funny moments",
                    "bgmi clutch highlights",
                    "free fire trending highlights",
                    "gta 5 roleplay india highlights",
                ],
            )
        ),
        trending_results_per_query=int(trending.get("results_per_query", 10)),
        trending_max_videos_per_run=int(trending.get("max_videos_per_run", 3)),
        max_video_age_days=int(trending.get("max_video_age_days", 14)),
        trending_sort_by_date=bool(trending.get("sort_by_date", True)),
        trending_require_creative_commons=bool(trending.get("require_creative_commons", False)),
        downloads_dir=_resolve_path(paths.get("downloads", "downloads")),
        output_dir=_resolve_path(paths.get("output", "output")),
        music_dir=_resolve_path(paths.get("music_dir", "music")),
        state_file=_resolve_path(paths.get("state_file", "state/processed.json")),
        token_file=_resolve_path(paths.get("token_file", "config/youtube_token.json")),
        cookies_file=_resolve_path(paths.get("cookies_file", "config/youtube_cookies.txt")),
        yt_dlp_cookies_from_browser=str(data.get("yt_dlp_cookies_from_browser", "")).strip(),
        client_secrets_file=_resolve_path(
            os.getenv("YOUTUBE_CLIENT_SECRETS", "config/client_secrets.json")
        ),
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        ollama_url=str(data.get("ollama_url", os.getenv("OLLAMA_URL", "http://127.0.0.1:11434"))).strip(),
        ollama_model=str(data.get("ollama_model", os.getenv("OLLAMA_MODEL", ""))).strip(),
    )


def load_creators(creators_path: Path | None = None) -> list[CreatorConfig]:
    """Load only enabled creators from the whitelist config."""
    path = creators_path or (ROOT_DIR / "config" / "creators.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    creators = [CreatorConfig(**item) for item in data.get("creators", [])]
    return [c for c in creators if c.enabled]
