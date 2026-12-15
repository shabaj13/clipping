"""Persistent state tracking for already-processed videos."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


class StateStore:
    """Tracks processed video IDs and generated clip records on disk."""

    def __init__(self, state_file: Path) -> None:
        self.state_file = state_file
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self._data: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        if not self.state_file.exists():
            return {"processed_videos": {}}
        return json.loads(self.state_file.read_text(encoding="utf-8"))

    def is_processed(self, video_id: str) -> bool:
        """Return True if the video ID has already been handled."""
        return video_id in self._data.get("processed_videos", {})

    def mark_processed(
        self,
        video_id: str,
        creator_name: str,
        status: str,
        clips: list[str] | None = None,
    ) -> None:
        """Record a video as processed and persist to disk."""
        self._data.setdefault("processed_videos", {})[video_id] = {
            "creator": creator_name,
            "status": status,
            "clips": clips or [],
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        self.state_file.write_text(
            json.dumps(self._data, indent=2),
            encoding="utf-8",
        )
