"""CLI entrypoint for the automated YouTube clipping pipeline."""

import argparse
import logging
import time

from src.config import CreatorConfig, Settings, load_creators, load_settings
from src.editor import render_clip
from src.highlights import select_highlights
from src.monitor import fetch_recent_video_urls, inspect_and_download, inspect_stream, search_trending_videos
from src.state import StateStore
from src.uploader import publish_clip

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("clipping")


def _process_video_url(
    url: str,
    creator: CreatorConfig,
    settings: Settings,
    state: StateStore,
) -> None:
    """Resolve stream (or download), extract highlights, render Shorts, and publish."""
    if settings.stream_only_clipping:
        video = inspect_stream(url, creator, settings, state)
    else:
        video = inspect_and_download(url, creator, settings, state)
    if not video:
        return

    segments = select_highlights(video, settings)
    if not segments:
        state.mark_processed(video.video_id, creator.name, "skipped:no_highlights")
        return

    published: list[str] = []
    for idx, seg in enumerate(segments, start=1):
        clip_path = render_clip(video, seg, idx, settings)
        result = publish_clip(clip_path, video, idx, settings)
        published.append(result)

    state.mark_processed(video.video_id, creator.name, "clipped", published)


def clip_trending_and_upload(dry_run: bool = False) -> None:
    """Search trending Indian vines & gamer videos, clip peak parts, and upload as Shorts."""
    settings = load_settings()
    state = StateStore(settings.state_file)
    hits = search_trending_videos(
        queries=settings.trending_queries,
        results_per_query=settings.trending_results_per_query,
        max_videos=settings.trending_max_videos_per_run,
        sort_by_date=settings.trending_sort_by_date,
    )
    if not hits:
        logger.warning("No trending videos found for queries: %s", settings.trending_queries)
        return

    for hit in hits:
        if dry_run:
            logger.info(
                "[DRY RUN] Trending hit (%s views): %s — %s",
                hit["view_count"],
                hit["title"],
                hit["url"],
            )
            continue

        creator = CreatorConfig(
            name=hit["channel"],
            channel_url=hit["url"],
            enabled=True,
            permission_type="trending_search",
            require_creative_commons=settings.trending_require_creative_commons,
            max_clips_per_video=1,
        )
        try:
            _process_video_url(hit["url"], creator, settings, state)
        except Exception as exc:
            logger.exception("Error processing trending video %s: %s", hit["url"], exc)


def run_once(dry_run: bool = False) -> None:
    """Run one full check-download-clip-publish cycle across enabled creators."""
    settings = load_settings()
    creators = load_creators()
    if not creators:
        logger.warning("No enabled creators found in config/creators.json.")
        return

    state = StateStore(settings.state_file)
    for creator in creators:
        logger.info("Checking creator: %s (%s)", creator.name, creator.permission_type)
        try:
            urls = fetch_recent_video_urls(creator, settings.lookback_videos)
        except Exception as exc:
            logger.error("Failed to fetch channel %s: %s", creator.name, exc)
            continue

        for url in urls:
            if dry_run:
                logger.info("[DRY RUN] Would inspect: %s", url)
                continue

            try:
                _process_video_url(url, creator, settings, state)
            except Exception as exc:
                logger.exception("Error processing %s: %s", url, exc)


def main() -> None:
    """Parse CLI arguments and run the pipeline."""
    parser = argparse.ArgumentParser(description="Automated YouTube clipping pipeline")
    parser.add_argument("--once", action="store_true", help="Run a single whitelist cycle and exit")
    parser.add_argument(
        "--trending",
        action="store_true",
        help="Search trending Indian vines/gamer videos, clip peak parts, and publish Shorts",
    )
    parser.add_argument("--ui", action="store_true", help="Launch the web Studio UI")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind the web Studio UI")
    parser.add_argument("--port", type=int, default=8000, help="Port for the web Studio UI")
    parser.add_argument("--dry-run", action="store_true", help="List candidate videos without downloading")
    args = parser.parse_args()

    if args.ui:
        import uvicorn

        uvicorn.run("src.app:app", host=args.host, port=args.port, reload=False)
        return

    if args.trending:
        clip_trending_and_upload(dry_run=args.dry_run)
        return

    if args.once or args.dry_run:
        run_once(dry_run=args.dry_run)
        return

    settings = load_settings()
    interval = max(1, settings.poll_interval_minutes) * 60
    logger.info("Starting continuous polling every %d minutes", settings.poll_interval_minutes)
    while True:
        run_once(dry_run=False)
        time.sleep(interval)


if __name__ == "__main__":
    main()
