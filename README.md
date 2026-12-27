# auto-video-editor

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square)
![Output 1080x1920](https://img.shields.io/badge/Output-1080x1920_Vertical-2F855A?style=flat-square)
![Pipeline 5-Stage](https://img.shields.io/badge/Pipeline-5--Stage_Automated-4A5568?style=flat-square)
![Deployment Cloud Run Jobs](https://img.shields.io/badge/Deployment-CLI_%7C_Cloud_Run_Jobs-1A73E8?style=flat-square)

An automated vertical (`1080x1920`) travel highlight video editing pipeline powered by computer vision, Gemini AI direction, beat-synced audio analysis, and MoviePy/FFmpeg rendering. Built to run standalone via CLI or as a containerized **Google Cloud Run Job**, and designed for clean embedding as a Git submodule.

---

## Table of Contents

- [Key Features](#key-features)
- [Pipeline Architecture](#pipeline-architecture)
- [Tech Stack](#tech-stack)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Quick Start](#quick-start)
- [Outputs](#outputs)
- [Cloud Run Jobs Deployment](#cloud-run-jobs-deployment)
- [Testing](#testing)
- [Project Structure](#project-structure)
- [Bundled Audio Assets](#bundled-audio-assets)

---

## Key Features

- **Stage 1 — Ingestion & Normalization**: Scans local folders or Firestore/Cloud Storage media buckets, fixing photo EXIF orientation, extracting capture timestamps and EXIF GPS coordinates, and probing video durations and representative frames.
- **Stage 2 — Deduplication, Curation & Vision Analysis**: Eliminates burst duplicates via `ImageHash`, filters blurry shots via OpenCV, optionally curates memorable moments via `gemini-decision-1` / `gemini-decision-2`, and extracts face smiles, focal points, landmarks, and scene labels with **Google Cloud Vision API** (plus a zero-key offline `local` fallback).
- **Stage 2.5 — Spatial Clustering & Quote Alignment**: Groups media into Haversine location clusters (`400m` default radius), matches trip POIs (`--spots`) or optional OSM Nominatim reverse-geocoded place names (`--geocode`), and aligns message-board quotes (`--quotes`) while strictly masking anonymous authors.
- **Duration-Driven Asset Tiers**: In `--duration auto` mode, output length scales automatically with deduplicated asset count (`<15` defers, `15-29` renders `30s`, `30-49` renders `60s`, `>=50` renders `90s`), alongside configurable `--pace` and `--scenic-ratio` controls.
- **Stage 3 — AI Director**: Uses the **Gemini API** (default `gemini-4-hydrogen` with automatic model fallback chain) to produce a structured `EditDecisionList` balancing location coverage, narrative pacing, video climax trimming, quote captions, and BGM mood selection.
- **Stage 4 — Beat-Synced BGM**: Extracts high-energy song segments via `librosa` RMS energy curves and snaps clip transitions onto musical downbeats.
- **Stage 5 — Vertical Rendering (`1080x1920`)**: Applies focal-point Ken Burns crops for portrait media, Gaussian-blurred backdrops for landscape media, CJK title cards, landmark badges, optional quote captions, and rotating outro styles (including `trip_recap` map pin collages).

---

## Pipeline Architecture

```mermaid
flowchart LR
    Src["Media Source (Local / Firestore + GCS)"] --> S1
    S1["Stage 1: Ingestion and EXIF/GPS"] --> S2
    S2["Stage 2: Dedup, Curation and Vision"] --> S25
    S25["Stage 2.5: Geo Clustering and Quotes"] --> S3
    S3["Stage 3: Gemini AI Director (EDL)"] --> S4
    S4["Stage 4: librosa Beat Snapping"] --> S5
    S5["Stage 5: 1080x1920 Rendering"] --> Out["Outputs (MP4, EDL, Report)"]
```

| Stage | Module(s) | Responsibility |
| --- | --- | --- |
| Stage 1 | `stages/loader.py`, `stages/firebase_source.py` | Local folder or Firestore/GCS media ingestion |
| Stage 2 | `stages/vision.py`, `stages/decision_curator.py`, `stages/video_selector.py` | Deduplication, blur filtering, Vision & Gemini curation |
| Stage 2.5 | `stages/geo_context.py` | Haversine clustering, POI matching, quote alignment |
| Stage 3 | `stages/director.py` | Structured `EditDecisionList` generation & BGM matching |
| Stage 4 | `stages/audio.py` | `librosa` RMS highlight extraction & beat-grid snapping |
| Stage 5 | `stages/renderer.py` | `1080x1920` FFmpeg/MoviePy composition & outro rendering |

---

## Tech Stack

| Layer | Technologies |
| --- | --- |
| **Core Runtime** | Python 3.10+, Pydantic v2, python-dotenv |
| **Vision & Image Processing** | Google Cloud Vision API, OpenCV (`opencv-python-headless`), Pillow, `pillow-heif`, `ImageHash` |
| **AI Direction & Curation** | Google GenAI SDK (`google-genai`, Gemini API) |
| **Audio Analysis** | `librosa`, `soundfile`, NumPy |
| **Video Composition** | MoviePy v2, FFmpeg (`imageio-ffmpeg`) |
| **Cloud & Deployment** | Google Cloud Firestore, Google Cloud Storage, Cloud Build, Cloud Run Jobs (`asia-northeast1`) |

---

## Prerequisites

- **Python** `>= 3.10`
- **FFmpeg** installed and available on `PATH` (pre-installed inside the provided `Dockerfile`)
- **Optional (for AI / Cloud mode)**:
  - Gemini API key (`GEMINI_API_KEY`)
  - Google Cloud Vision service account JSON (`GOOGLE_APPLICATION_CREDENTIALS`)

> [!NOTE]
> No API keys or GCP credentials are required to test the pipeline locally. Pass `--vision local --director local` to run completely offline.

---

## Installation

### Standalone (macOS / Linux)

```bash
git clone https://github.com/hemrhut7/auto-video-editor.git
cd auto-video-editor

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
pip install -e ".[dev]"
```

### Standalone (Windows PowerShell)

```powershell
git clone https://github.com/hemrhut7/auto-video-editor.git
cd auto-video-editor

python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
pip install -e ".[dev]"
```

> [!TIP]
> To include Firestore and Cloud Storage dependencies for Cloud Run Jobs development, install with `pip install -e ".[cloud,dev]"`.

### Embedding as a Git Submodule

```bash
git submodule add https://github.com/hemrhut7/auto-video-editor.git modules/auto-video-editor
git submodule update --init --recursive
```

---

## Configuration

Copy `.env.example` to `.env` in the repository root and fill in your credentials:

```bash
cp .env.example .env
```

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-4-hydrogen
GOOGLE_APPLICATION_CREDENTIALS=./credentials/gcp-service-account.json
```

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `GEMINI_API_KEY` | AI mode | — | Primary Gemini API key for Stage 3 director and video segment selection |
| `GEMINI_API_KEY_FREE` | Optional | — | Optional free-tier Gemini key used by Stage 2c decision curation |
| `GEMINI_MODEL` | Optional | `gemini-4-hydrogen` | Primary Gemini model (with automatic fallback chain) |
| `GOOGLE_APPLICATION_CREDENTIALS` | GCP Vision | — | Path to GCP service account JSON for Cloud Vision / Firestore / GCS |
| `MUSIC_DIR` | Optional | `./assets/music` | Override path to `music_library.json` and MP3 tracks |

---

## Quick Start

### 1. Offline Local Mode (No API Keys Required)

```bash
auto-video-editor \
  --input "/path/to/photos" \
  --duration 20 \
  --vision local \
  --director local
```

### 2. Full AI Mode (Auto Duration + Cloud Vision + Gemini Director)

```bash
auto-video-editor \
  --input "/path/to/photos" \
  --output "./output/day01" \
  --duration auto \
  --pace energetic \
  --scenic-ratio 0.35 \
  --title "Trip Highlights DAY 01" \
  --subtitle "2027 Travel Log" \
  --vision gcp \
  --director gemini
```

### Auto Duration Tiers (`--duration auto`)

| Deduplicated Assets | Action / Output Length | Configurable Flag |
| --- | --- | --- |
| `< 15` | Deferred (writes deferred JSON report) | `--min-assets-30s` |
| `15 - 29` | `30s` highlight | `--min-assets-30s` |
| `30 - 49` | `60s` highlight | `--min-assets-60s` |
| `>= 50` | `90s` highlight | `--min-assets-90s` |

For the complete CLI flag reference, `--quotes` / `--spots` / `--geocode` recipes, and Cloud Run environment variables, see [usage.md](usage.md).

---

## Outputs

Each run writes artifacts into `--output` (default `./output`):

- `Highlight_<timestamp>.mp4` — Final `1080x1920` H.264/AAC vertical highlight video.
- `edl_<timestamp>.json` — Structured `EditDecisionList` (selected clips, timestamps, transitions, captions, and BGM metadata).
- `report_<timestamp>.json` — Execution summary including asset counts, selected landmarks, model used, and music attribution.
- `report_deferred_<timestamp>.json` — Written instead of a video when `--duration auto` defers due to insufficient assets.

---

## Cloud Run Jobs Deployment

The Docker image runs `python -m auto_video_editor.cloud_run`, driven entirely by environment variables (`TRIP_ID`, `GCS_BUCKET`, `TARGET_DATE`, `HIGHLIGHT_MODE`, etc.) with zero hardcoded trip values.

Deploy to `asia-northeast1` via Cloud Build (`cloudbuild.yaml`):

```bash
gcloud builds submit --config cloudbuild.yaml --project <YOUR_GCP_PROJECT_ID>
```

See [usage.md](usage.md#3-cloud-run-jobs-execution) for all supported Cloud Run Jobs environment variables.

---

## Testing

Run the full unit and smoke test suite (12 test modules under `tests/`):

```bash
pytest -v
```

---

## Project Structure

```text
auto-video-editor/
├── assets/music/               # Bundled BGM library & music_library.json
├── src/auto_video_editor/
│   ├── cli.py                  # Standalone CLI entrypoint
│   ├── cloud_run.py            # Cloud Run Jobs entrypoint (env-driven)
│   ├── config.py               # PipelineConfig & credential resolution
│   ├── duration.py             # Auto duration tiers & deferral logic
│   ├── models.py               # Pydantic data models & EDL schemas
│   ├── pipeline.py             # End-to-end 5-stage orchestrator
│   └── stages/                 # Stage 1-5 implementations
├── tests/                      # Pytest unit & smoke test suite
├── cloudbuild.yaml             # Cloud Build -> Artifact Registry -> Cloud Run Job
├── Dockerfile                  # Cloud Run Jobs container image (asia-northeast1)
├── pyproject.toml              # Package metadata & dependencies
├── requirements.txt            # Pinned/base runtime requirements
├── .env.example                # Environment variable template
├── README.md
└── usage.md                    # Complete CLI & Cloud Run reference
```

---

## Bundled Audio Assets

Background music tracks under `assets/music/` are indexed in `assets/music/music_library.json` with mood tags and license metadata (including CC0 1.0 Public Domain tracks from Open Lo-Fi). Track credits are automatically formatted into rendered video outros and JSON run reports.
