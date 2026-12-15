"""Clip metadata generation and YouTube Data API v3 uploading."""

import json
import logging
from pathlib import Path
import re
from typing import Any

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

from src.ai_client import generate_ai_text
from src.config import Settings
from src.monitor import DownloadedVideo

logger = logging.getLogger(__name__)

YOUTUBE_SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
]


def build_hook_caption(title: str) -> str:
    """Create a punchy uppercase hook caption for the top of the Short."""
    cleaned = re.split(r"\s*[|•—]\s*", title)[0]
    cleaned = re.sub(r"\[[^\]]*\]|\([^)]*\)|#\S+", "", cleaned)
    words = [w for w in cleaned.strip().split() if w]
    hook = " ".join(words[:7]).upper()
    return hook or "WAIT FOR THIS MOMENT!"


_HOOK_KEYWORDS = {
    "clutch", "insane", "crazy", "omg", "what", "wait", "watch", "headshot",
    "knocked", "killed", "dead", "win", "won", "lost", "police", "arrest",
    "crash", "scam", "hack", "hacker", "wtf", "shocked", "1v4", "1v3", "1v2",
    "booyah", "chicken", "run", "help", "stop", "why", "how", "impossible",
    "unbelievable", "bro", "god", "save", "snipe", "wipe", "squad", "finish",
}
_LEADING_FILLERS = {"and", "so", "but", "like", "uh", "um", "well", "okay", "ok", "then", "because", "yeah"}


def _local_hook_from_transcript(transcript_text: str) -> str | None:
    """Pick the punchiest 3-7 word phrase from a clip's spoken captions."""
    cleaned = re.sub(r"\s+", " ", transcript_text).strip()
    if len(cleaned.split()) < 3:
        return None

    raw_phrases = [p.strip() for p in re.split(r"[.!?\n]+", cleaned) if p.strip()]
    candidates: list[tuple[str, bool]] = []
    for phrase in raw_phrases:
        words = phrase.split()
        if len(words) <= 8:
            candidates.append((phrase, phrase in transcript_text and any(c in transcript_text for c in "!?")))
        else:
            for i in range(0, len(words) - 2, 3):
                candidates.append((" ".join(words[i : i + 7]), False))

    best_score = -1.0
    best_phrase: str | None = None
    for phrase, has_punct in candidates:
        words = phrase.split()
        while words and words[0].lower().strip(",;:") in _LEADING_FILLERS:
            words.pop(0)
        if len(words) < 3:
            continue
        words = words[:7]
        lower_words = [re.sub(r"[^a-z0-9]", "", w.lower()) for w in words]
        score = sum(0.5 for w in lower_words if len(w) >= 4)
        score += sum(3.0 for w in lower_words if w in _HOOK_KEYWORDS)
        if has_punct:
            score += 2.0
        if score > best_score:
            best_score = score
            best_phrase = " ".join(words).upper()

    return best_phrase


def generate_clip_hook_title(
    transcript_text: str,
    fallback_title: str,
    settings: Settings | None = None,
) -> str:
    """Analyze a clip's spoken captions to generate a matching hook title."""
    cleaned = re.sub(r"\s+", " ", transcript_text or "").strip()
    if len(cleaned.split()) < 3:
        return build_hook_caption(fallback_title)

    if settings and (settings.ollama_model or settings.gemini_api_key):
        try:
            prompt = (
                "Analyze and summarize this short video clip's captions into ONE catchy, viral "
                "YouTube Shorts title (3 to 6 words, no quotes, no hashtags, no emojis) "
                "that describes what actually happens in THIS clip.\n"
                f"Context: {fallback_title}\n"
                f"Clip captions:\n{cleaned[:3000]}"
            )
            ai_out = generate_ai_text(prompt, settings, timeout_sec=15.0)
            if ai_out:
                raw = ai_out.strip().splitlines()[0]
                raw = re.sub(r'["\'`#*]+', "", raw).strip()
                words = [w for w in raw.split() if w][:8]
                if len(words) >= 2:
                    return " ".join(words).upper()
        except Exception as exc:
            logger.warning("AI clip hook title failed (%s); using local caption analysis", exc)

    return _local_hook_from_transcript(cleaned) or build_hook_caption(fallback_title)


def build_reach_tags(title: str, creator_name: str, hook: str = "") -> list[str]:
    """Generate high-ranking YouTube Shorts tags for search & feed discovery."""
    lower = f"{title} {hook}".lower()
    tags = [
        "Shorts",
        "YouTubeShorts",
        "GamingShorts",
        "IndianGaming",
        "IndianGamingCommunity",
        "ViralGaming",
        "TrendingGaming",
        "GamingClips",
        creator_name,
    ]
    keyword_tag_map = {
        "gta": ["GTA5", "GTA6", "GTARoleplay", "GTAIndia", "GTAFunnyMoments", "GTA5RP"],
        "bgmi": ["BGMI", "BGMIClutch", "BGMIHighlights", "BGMIIndia", "BGMIShorts", "PUBGMobile"],
        "pubg": ["BGMI", "PUBGMobile", "PUBGHighlights", "PUBGShorts"],
        "pmgc": ["PMGC", "PMGC2026", "BGMIEsports", "PUBGMobileEsports", "Snax"],
        "wwcd": ["WWCD", "BGMIClutch", "BGMIEsports"],
        "free fire": ["FreeFire", "FreeFireIndia", "FreeFireHighlights", "FFShorts"],
        "freefire": ["FreeFire", "FreeFireIndia", "FreeFireHighlights", "FFShorts"],
        "valorant": ["Valorant", "ValorantIndia", "ValorantClips", "ValorantShorts"],
        "snax": ["Snax", "SnaxGaming", "SnaxWatchparty"],
        "jonathan": ["JonathanGaming", "BGMIClutch"],
        "scout": ["ScoutOP", "BGMIIndia"],
        "mortal": ["Mortal", "SoulMortal", "S8UL"],
        "techno": ["TechnoGamerz", "GTA5India"],
    }
    for keyword, extra in keyword_tag_map.items():
        if keyword in lower:
            tags.extend(extra)

    # Deduplicate while preserving order and staying under YouTube's 500-char tag budget.
    seen: set[str] = set()
    result: list[str] = []
    total_chars = 0
    for tag in tags:
        clean = tag.strip()
        key = clean.lower()
        if not clean or key in seen:
            continue
        if total_chars + len(clean) + 1 > 480:
            break
        seen.add(key)
        result.append(clean)
        total_chars += len(clean) + 1
    return result


_KEEP_UPPER = {
    "GTA", "GTA5", "GTA6", "BGMI", "PUBG", "OMG", "WTF", "FPS", "RP", "FF",
    "1V4", "1V3", "1V2", "PMGC", "OP", "WWCD", "NS", "IGC",
}


def _pick_title_emoji(text: str) -> str:
    lower = text.lower()
    if any(w in lower for w in ("miss", "fail", "rip", "choke", "lost", "dead")):
        return "💀"
    if any(w in lower for w in ("shock", "wtf", "what", "omg", "wait", "no way")):
        return "😱"
    if any(w in lower for w in ("funny", "lol", "laugh", "roast", "voice", "haha")):
        return "😂"
    return "🔥"


def _format_yt_title_text(hook: str) -> str:
    """Convert all-caps hook into clean, human-readable Title Case while preserving acronyms."""
    words = []
    for w in hook.strip().split():
        bare = re.sub(r"[^A-Za-z0-9]", "", w).upper()
        if bare in _KEEP_UPPER:
            words.append(w.upper())
        else:
            words.append(w.capitalize())
    return " ".join(words)


def _game_hashtag(video_title: str) -> str:
    lower = video_title.lower()
    if any(k in lower for k in ("bgmi", "pubg", "pmgc", "wwcd", "soul", "s8ul", "goblin", "legit", "joker", "snax")):
        tags = ["#pubgmobile", "#bgmi"]
        if any(k in lower for k in ("soul", "s8ul", "legit", "joker", "goblin", "nakul")):
            tags.append("#iqoosoul")
        if "pmgc" in lower or "gauntlet" in lower:
            tags.append("#pmgc")
        for player, htag in (
            ("legit", "#soullegit"),
            ("joker", "#souljoker"),
            ("goblin", "#soulgoblin"),
            ("nakul", "#soulnakul"),
            ("snax", "#snax"),
            ("jonathan", "#jonathangaming"),
        ):
            if player in lower and htag not in tags:
                tags.append(htag)
                break
        return " ".join(tags[:4])
    if "gta" in lower:
        return "#gta5 #gtarp #shorts"
    if "free fire" in lower or "freefire" in lower:
        return "#freefire #freefireindia #shorts"
    if "valorant" in lower:
        return "#valorant #valorantindia #shorts"
    return "#gaming #shorts"


def build_clip_metadata(
    video: DownloadedVideo,
    clip_index: int,
    hook_title: str | None = None,
) -> dict[str, Any]:
    """Generate @AriesS8uL-style punchy Short title with niche hashtags and clean description."""
    hook = (hook_title or "").strip() or build_hook_caption(video.title)
    pretty_hook = _format_yt_title_text(hook)
    emoji = _pick_title_emoji(f"{hook} {video.title}")
    suffix = _game_hashtag(f"{video.title} {hook}")
    max_hook_len = 96 - len(suffix)
    if len(pretty_hook) > max_hook_len:
        pretty_hook = pretty_hook[: max_hook_len - 1].rsplit(" ", 1)[0].rstrip(",;:-") + "…"
    title = f"{pretty_hook} {emoji} {suffix}"

    tags = build_reach_tags(video.title, video.creator.name, hook=hook)
    attribution = video.creator.attribution_template.format(
        creator=video.creator.name,
        url=video.webpage_url,
    )
    description = f"{attribution}".strip()
    return {
        "title": title[:100],
        "description": description,
        "tags": tags,
        "categoryId": "20",
    }


def _load_credentials(settings: Settings, interactive: bool = False) -> Credentials | None:
    creds: Credentials | None = None
    if settings.token_file.exists():
        creds = Credentials.from_authorized_user_file(str(settings.token_file), YOUTUBE_SCOPES)

    if creds and creds.valid:
        return creds

    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
        settings.token_file.parent.mkdir(parents=True, exist_ok=True)
        settings.token_file.write_text(creds.to_json(), encoding="utf-8")
        return creds

    if not interactive:
        return None

    if not settings.client_secrets_file.exists():
        raise FileNotFoundError(
            f"Missing YouTube OAuth client secrets at {settings.client_secrets_file}"
        )
    flow = InstalledAppFlow.from_client_secrets_file(
        str(settings.client_secrets_file), YOUTUBE_SCOPES
    )
    creds = flow.run_local_server(port=0)
    settings.token_file.parent.mkdir(parents=True, exist_ok=True)
    settings.token_file.write_text(creds.to_json(), encoding="utf-8")
    return creds


def _get_youtube_service(settings: Settings):
    creds = _load_credentials(settings, interactive=True)
    return build("youtube", "v3", credentials=creds)


def get_auth_status(settings: Settings) -> dict[str, Any]:
    """Return current YouTube OAuth login status and connected channel info."""
    has_secrets = settings.client_secrets_file.exists()
    creds = _load_credentials(settings, interactive=False)
    if not creds:
        return {
            "has_client_secrets": has_secrets,
            "authenticated": False,
            "channel_title": None,
            "channel_id": None,
        }

    try:
        youtube = build("youtube", "v3", credentials=creds)
        resp = youtube.channels().list(part="snippet", mine=True).execute()
        items = resp.get("items") or []
        if items:
            snippet = items[0].get("snippet", {})
            return {
                "has_client_secrets": has_secrets,
                "authenticated": True,
                "channel_title": snippet.get("title"),
                "channel_id": items[0].get("id"),
            }
    except Exception as exc:
        logger.warning("Could not fetch YouTube channel profile: %s", exc)

    return {
        "has_client_secrets": has_secrets,
        "authenticated": True,
        "channel_title": "Connected YouTube Account",
        "channel_id": None,
    }


def fetch_video_statistics(video_ids: list[str], settings: Settings) -> dict[str, dict[str, int]]:
    """Fetch view, like, and comment counts for uploaded YouTube video IDs."""
    clean_ids = [vid.strip() for vid in video_ids if vid and vid.strip()]
    if not clean_ids:
        return {}
    creds = _load_credentials(settings, interactive=False)
    if not creds:
        return {}
    try:
        youtube = build("youtube", "v3", credentials=creds)
        stats_map: dict[str, dict[str, int]] = {}
        for i in range(0, len(clean_ids), 50):
            batch = clean_ids[i : i + 50]
            resp = youtube.videos().list(part="statistics", id=",".join(batch)).execute()
            for item in resp.get("items") or []:
                s = item.get("statistics") or {}
                stats_map[item["id"]] = {
                    "views": int(s.get("viewCount") or 0),
                    "likes": int(s.get("likeCount") or 0),
                    "comments": int(s.get("commentCount") or 0),
                }
        return stats_map
    except Exception as exc:
        logger.warning("Could not fetch YouTube video statistics: %s", exc)
        return {}


def login_youtube(settings: Settings) -> dict[str, Any]:
    """Run interactive OAuth login and return updated auth status."""
    _load_credentials(settings, interactive=True)
    return get_auth_status(settings)


def logout_youtube(settings: Settings) -> None:
    """Remove stored OAuth token to sign out."""
    if settings.token_file.exists():
        settings.token_file.unlink()


def build_upload_body(
    title: str,
    description: str,
    tags: list[str],
    category_id: str,
    privacy_status: str,
    publish_at: str | None = None,
) -> dict[str, Any]:
    """Build YouTube videos.insert request body, supporting scheduled publishAt."""
    status: dict[str, Any] = {
        "privacyStatus": "private" if publish_at else privacy_status,
        "selfDeclaredMadeForKids": False,
    }
    if publish_at:
        status["publishAt"] = publish_at

    return {
        "snippet": {
            "title": title[:100],
            "description": description,
            "tags": tags,
            "categoryId": category_id,
        },
        "status": status,
    }


def upload_clip_file(
    clip_path: Path,
    title: str,
    description: str,
    tags: list[str],
    category_id: str,
    privacy_status: str,
    settings: Settings,
    publish_at: str | None = None,
) -> str:
    """Upload a rendered MP4 clip to YouTube, optionally scheduled via publishAt."""
    youtube = _get_youtube_service(settings)
    body = build_upload_body(
        title=title,
        description=description,
        tags=tags,
        category_id=category_id,
        privacy_status=privacy_status,
        publish_at=publish_at,
    )
    media = MediaFileUpload(str(clip_path), mimetype="video/mp4", resumable=True)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    response = request.execute()
    uploaded_id = response["id"]
    logger.info("Uploaded to YouTube: https://youtube.com/shorts/%s", uploaded_id)
    return uploaded_id


def publish_clip(
    clip_path: Path,
    video: DownloadedVideo,
    clip_index: int,
    settings: Settings,
    publish_at: str | None = None,
) -> str:
    """Save clip metadata locally and optionally upload to YouTube."""
    meta = build_clip_metadata(video, clip_index)
    meta_path = clip_path.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if settings.upload_mode != "youtube":
        logger.info("Saved locally (upload_mode=%s): %s", settings.upload_mode, clip_path)
        return str(clip_path)

    return upload_clip_file(
        clip_path=clip_path,
        title=meta["title"],
        description=meta["description"],
        tags=meta["tags"],
        category_id=meta["categoryId"],
        privacy_status=settings.youtube_privacy_status,
        settings=settings,
        publish_at=publish_at,
    )
