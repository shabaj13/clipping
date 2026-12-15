<div align="center">

# 🎬 YT Auto-Clipper Studio

**Automated YouTube-to-Shorts clipping pipeline with AI highlight detection, Whisper captions, dynamic vertical framing, and a built-in Web Studio UI.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Studio_UI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![FFmpeg](https://img.shields.io/badge/FFmpeg-9%3A16_Rendering-007808?style=for-the-badge&logo=ffmpeg&logoColor=white)
![yt-dlp](https://img.shields.io/badge/yt--dlp-Ingestion-FF0000?style=for-the-badge&logo=youtube&logoColor=white)
![License](https://img.shields.io/badge/YouTube_API-v3-CC0000?style=for-the-badge&logo=youtube&logoColor=white)

</div>

---

## ✨ Overview

**YT Auto-Clipper Studio** monitors whitelisted creators or trending searches, detects peak highlight moments, renders vertical **9:16 YouTube Shorts** with burned-in captions and optional background music via `ffmpeg`, and either saves them locally or uploads them directly to YouTube via the **YouTube Data API v3**.

It runs both as a **headless CLI pipeline** (single pass, trending search, or continuous polling) and as an interactive **FastAPI Web Studio UI** for previewing, customizing, managing jobs, and publishing clips.

---

## 🚀 Features

| Capability | Description |
| :--- | :--- |
| **Creator Monitoring** | Polls whitelisted channels from `config/creators.json` with configurable lookback and optional Creative Commons verification. |
| **Trending Discovery** | Searches trending topics/queries (`--trending`) and picks peak videos automatically. |
| **Stream-Only or Download** | Supports downloading sources locally or streaming directly via `stream_only_clipping`. |
| **Smart Highlight Detection** | Uses YouTube's Most-Replayed heatmap, optional **Gemini / OpenAI / Ollama** AI scoring on transcripts, custom timestamp parsing, or fallback spacing. |
| **Auto Captions (Whisper)** | Transcribes audio locally using `faster-whisper` and burns stylized captions into clips. |
| **Vertical 9:16 Rendering** | Renders Shorts via `ffmpeg` with layout modes (e.g. `black_bar`), webcam corner presets, watermarks, and background music mixing. |
| **Background Music Support** | Bundles copyright-free NCS tracks in `music/` with configurable volume mixing. |
| **YouTube Data API v3 Upload** | Saves clips to `output/` by default or auto-uploads as `private`/`public` Shorts using OAuth 2.0. |
| **Web Studio UI** | Built-in FastAPI dashboard (`--ui`) with async clip generation jobs, cancellation, metadata editing, and YouTube auth controls. |

---

## 🔄 Pipeline Architecture

```mermaid
flowchart LR
    A[Creator Channels / Trending Search] --> B[Monitor & Ingest<br/>yt-dlp]
    B --> C[Highlight Selection<br/>Heatmap · AI · Custom]
    C --> D[Transcription<br/>faster-whisper]
    D --> E[Vertical Render<br/>FFmpeg 9:16 + Music + Captions]
    E --> F{Upload Mode}
    F -->|local_only| G[output/]
    F -->|youtube| H[YouTube Data API v3]
```

---

## 📁 Project Structure

```text
clipping/
├── config/
│   ├── creators.json          # Whitelisted creators & permission settings
│   └── settings.json          # Pipeline, rendering, Whisper, music & upload config
├── music/                     # Royalty-free background music tracks (.mp3/.wav/.m4a)
├── src/
│   ├── ai_client.py           # Optional LLM client (Gemini / OpenAI / Ollama)
│   ├── app.py                 # FastAPI Web Studio UI & REST API
│   ├── config.py              # Settings & creator config loaders
│   ├── editor.py              # FFmpeg vertical clipping, captions & audio mixing
│   ├── highlights.py          # Heatmap, AI transcript scoring & custom timestamps
│   ├── main.py                # CLI entrypoint
│   ├── monitor.py             # yt-dlp channel polling, search & stream/download
│   ├── state.py               # Processed video state tracking
│   ├── transcribe.py          # faster-whisper speech-to-text transcription
│   └── uploader.py            # YouTube Data API v3 OAuth & upload helpers
├── tests/
│   └── test_pipeline.py       # Pipeline unit tests
├── web/
│   └── index.html             # Studio UI frontend
├── .env.example               # Environment variable template
├── .gitignore
└── requirements.txt
```

---

## ⚡ Quick Start

### Prerequisites

- **Python 3.10+**
- **FFmpeg** installed and available on your `PATH`

### 1. Clone & Install

```bash
git clone https://github.com/shabaj13/clipping.git
cd clipping
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment (Optional)

Copy `.env.example` to `.env` and add API keys if you want AI-assisted highlight selection or YouTube uploads:

```env
# Optional: OpenAI-compatible API key for LLM highlight selection & title generation
OPENAI_API_KEY=

# Optional: Google Gemini API key for AI highlight selection from transcripts
GEMINI_API_KEY=

# Path to YouTube Data API v3 OAuth client secrets (from Google Cloud Console)
YOUTUBE_CLIENT_SECRETS=config/client_secrets.json
```

### 3. Add Creators

Edit `config/creators.json` to whitelist creators who allow clipping:

- Set `"enabled": true` for channels you want to monitor.
- Set `"require_creative_commons": true` to verify a video's YouTube license is Creative Commons before processing.

---

## 🖥️ Usage

### Web Studio UI

Launch the interactive dashboard at `http://localhost:8000`:

```bash
python -m src.main --ui
```

Custom host and port:

```bash
python -m src.main --ui --host 127.0.0.1 --port 8080
```

### CLI Modes

| Command | Description |
| :--- | :--- |
| `python -m src.main --dry-run` | List candidate videos without downloading or rendering. |
| `python -m src.main --once` | Run a single check → clip → publish pass across enabled creators. |
| `python -m src.main --trending` | Search trending queries from `config/settings.json`, clip peak moments, and publish Shorts. |
| `python -m src.main` | Run continuously on the configured `poll_interval_minutes` schedule. |

---

## ⚙️ Key Configuration (`config/settings.json`)

| Setting | Default | Description |
| :--- | :--- | :--- |
| `poll_interval_minutes` | `60` | Interval between polling runs in continuous mode. |
| `lookback_videos` | `3` | Number of recent videos to inspect per creator. |
| `clip_min_seconds` / `clip_max_seconds` | `35` / `50` | Target duration range for rendered Shorts. |
| `layout_mode` | `"black_bar"` | Vertical framing layout mode. |
| `webcam_corner` | `"top_left"` | Source webcam region hint for framing. |
| `burn_subtitles` / `use_whisper_captions` | `true` / `true` | Enable burned-in captions using `faster-whisper`. |
| `whisper_model` | `"tiny"` | Whisper model size (`tiny`, `base`, `small`, etc.). |
| `channel_watermark` | `"@jango_playz"` | Watermark text rendered on clips. |
| `ollama_url` / `ollama_model` | `http://127.0.0.1:11434` | Optional local Ollama endpoint for LLM tasks. |
| `music_enabled` / `music_volume` | `true` / `0.12` | Toggle and mix royalty-free background music from `music/`. |
| `upload_mode` | `"local_only"` | `"local_only"` (saves to `output/`) or `"youtube"` (auto-upload). |
| `youtube_privacy_status` | `"private"` | Default privacy for uploaded Shorts (`private`, `unlisted`, `public`). |

---

## 🔑 YouTube Auto-Upload Setup (Optional)

1. In [Google Cloud Console](https://console.cloud.google.com/), create a project and enable **YouTube Data API v3**.
2. Create an **OAuth 2.0 Client ID** (Desktop app) and download the JSON file to `config/client_secrets.json`.
3. In `config/settings.json`, set:
   ```json
   "upload_mode": "youtube",
   "youtube_privacy_status": "private"
   ```
4. Authenticate via the **Web Studio UI** or on your first upload run.

> **Security Note:** `.env`, `config/client_secrets.json`, `config/youtube_token.json`, and `config/youtube_cookies.txt` are gitignored so credentials are never committed.

---

## 🧪 Running Tests

```bash
pytest
```

---

## 🤝 Responsible Use

Only clip and republish content from creators who explicitly allow clipping or under licenses (such as Creative Commons) that permit reuse. The `music/` directory ships with NCS (NoCopyrightSounds) tracks — remember to include appropriate track credits in your video descriptions when required.

---

<div align="center">

Made with ❤️ by **[@shabaj13](https://github.com/shabaj13)**

</div>
