# Usage & Command Reference

Common CLI recipes, Cloud Run Jobs environment variables, and deployment commands for `auto-video-editor`.

---

## 1. Local CLI Usage

### Full AI Mode (Auto Duration + Cloud Vision + Gemini Director)

```powershell
.\.venv\Scripts\python -m auto_video_editor `
  --input "C:\path\to\photos" `
  --duration auto `
  --pace energetic `
  --scenic-ratio 0.35 `
  --title "Trip Highlights DAY 01" `
  --subtitle "2027 Travel Log" `
  --vision gcp `
  --director gemini
```

### Offline Local Mode (No API Keys Required)

```powershell
.\.venv\Scripts\python -m auto_video_editor `
  --input "C:\path\to\photos" `
  --duration 20 `
  --vision local `
  --director local
```

### With Quotes, POI Spots, and Geocoding

```powershell
.\.venv\Scripts\python -m auto_video_editor `
  --input "C:\path\to\photos" `
  --output ".\output\day01" `
  --duration 60 `
  --pace balanced `
  --quotes ".\quotes.json" `
  --spots ".\spots.json" `
  --geocode `
  --vision gcp `
  --director gemini
```

### Disable Quote Captions or Decision Curation

```powershell
.\.venv\Scripts\python -m auto_video_editor `
  --input "C:\path\to\photos" `
  --duration 30 `
  --no-captions `
  --no-decision-curation
```

---

## 2. Key CLI Flags

| Flag | Default | Description |
| --- | --- | --- |
| `--input` | Required | Folder containing input photos and video clips |
| `--output` | `./output` | Output folder for rendered MP4, EDL, and report |
| `--duration` | `auto` | Target seconds or `auto` (`<15` defer, `15-29`: `30s`, `30-49`: `60s`, `>=50`: `90s`) |
| `--pace` | `energetic` | Editing pace (`relaxed`, `balanced`, `energetic`) |
| `--scenic-ratio` | `None` | Target ratio (`0.0`-`1.0`) of pure scenic photos in selected clips |
| `--title` | `Travel Highlights` | Intro main title |
| `--subtitle` | `""` | Intro subtitle |
| `--vision` | `gcp` | Stage 2 vision backend (`gcp` or `local`) |
| `--director` | `gemini` | Stage 3 director backend (`gemini` or `local`) |
| `--gemini-model` | `gemini-4-hydrogen` | Primary Gemini model for Stage 3 director |
| `--quotes` | `None` | Optional JSON file with message-board quotes |
| `--spots` | `None` | Optional JSON file with trip POI coordinates |
| `--no-captions` | `False` | Skip rendering quote captions on video frames |
| `--no-decision-curation` | `False` | Disable Stage 2c `gemini-decision-1` photo curation |
| `--geocode` | `False` | Enable OSM Nominatim reverse geocoding per cluster centroid |
| `--music-dir` | `./assets/music` | Directory containing `music_library.json` and MP3 files |
| `--fps` | `30` | Output video frame rate |
| `--env-file` | `None` | Custom `.env` file path |

---

## 3. Cloud Run Jobs Execution

The container entrypoint (`python -m auto_video_editor.cloud_run`) is driven by environment variables:

| Variable | Required | Description |
| --- | --- | --- |
| `TRIP_ID` | Yes | Firestore trip document ID |
| `GCS_BUCKET` | Yes | Cloud Storage bucket name for media and output highlights |
| `TARGET_DATE` | No | Target `YYYY-MM-DD` (or `trip_recap`); defaults to current date |
| `TARGET_DATES` | No | Comma-separated `YYYY-MM-DD` list to override pending date resolution |
| `HIGHLIGHT_MODE` | No | `daily` (default) or `trip_recap` |
| `TARGET_DURATION` | No | Explicit target duration in seconds (overrides automatic `days * 18s ±20%` scaling) |
| `OUTPUT_DOC_ID` | No | Custom Firestore doc ID & GCS filename stem (e.g., `trip_recap_90s`) to avoid overwriting |
| `NO_OVERWRITE` | No | Set `1` / `true` to auto-append version suffix (`_v2`, `_v3`...) if target doc already exists |
| `TITLE_SUFFIX` | No | Optional suffix appended to the highlight title (defaults to `(vN)` when auto-versioned) |
| `SUPPRESS_PUSH` | No | Set `1` / `true` to write `suppressPush: true` (shows in UI, skips FCM push notification) |
| `SKIP_STATE_UPDATE` | No | Set `1` / `true` to skip updating `_state` (defaults to `true` when `NO_OVERWRITE` or `OUTPUT_DOC_ID` is set) |
| `FORCE_REINCLUDE` | No | Set `1` / `true` to include previously used assets |
| `GEMINI_API_KEY` | Recommended | Gemini API key for Stage 3 director and video selector |
| `GEMINI_API_KEY_FREE` | Optional | Free-tier Gemini API key for decision curation |

---

## 4. Build & Deploy (Cloud Build -> Cloud Run)

```powershell
cd modules/auto-video-editor
gcloud builds submit --config cloudbuild.yaml --project <YOUR_GCP_PROJECT_ID>
```

---

## 5. Submodule Remote Setup

```powershell
cd modules/auto-video-editor
git remote set-url origin https://github.com/<your-username>/auto-video-editor.git
git push -u origin main
```

Then update `.gitmodules` in the parent repository and run `git submodule sync`.

---

## 6. Running Tests

```powershell
.\.venv\Scripts\pytest -v
```
