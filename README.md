# Automated YouTube Clipping Pipeline

Monitors **whitelisted creators who allow clipping**, finds highlight moments (via YouTube's Most-Replayed heatmap or fallback spacing), renders 9:16 vertical Shorts with burned-in captions via `ffmpeg`, and saves locally or uploads via the YouTube Data API v3.

## Setup

1. **Create & activate virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **Add creators who allow clipping** in `config/creators.json` (set `"enabled": true`).
   - Set `"require_creative_commons": true` if you want the pipeline to automatically verify the video's YouTube license is Creative Commons before downloading.
3. **Run:**
   - Dry run: `python -m src.main --dry-run`
   - Single pass (saves to `output/` by default): `python -m src.main --once`
   - Continuous polling: `python -m src.main`
4. **Enable YouTube auto-upload (optional):**
   - Download OAuth `client_secrets.json` from Google Cloud Console (YouTube Data API v3) into `config/client_secrets.json`.
   - In `config/settings.json`, set `"upload_mode": "youtube"` (and `"youtube_privacy_status": "private"` or `"public"`).
