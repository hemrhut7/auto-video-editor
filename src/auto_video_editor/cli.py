from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from .config import DEFAULT_MODULE_ROOT, PipelineConfig
from .pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="auto-video-editor",
        description="Automated travel highlight video editor (5-stage pipeline).",
    )
    parser.add_argument("--input", required=True, type=Path, help="Folder containing photos/videos")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_MODULE_ROOT / "output",
        help="Output folder for rendered MP4, EDL, and report",
    )
    parser.add_argument(
        "--duration",
        default="auto",
        help="Target duration in seconds or 'auto' (default: auto -> <15 defer, 15-29: 30s, 30-49: 60s, >=50: 90s)",
    )
    parser.add_argument(
        "--min-assets-30s",
        type=int,
        default=15,
        help="Minimum deduplicated assets required for 30s video in auto mode (below this defers)",
    )
    parser.add_argument(
        "--min-assets-60s",
        type=int,
        default=30,
        help="Minimum deduplicated assets required for 60s video in auto mode",
    )
    parser.add_argument(
        "--min-assets-90s",
        type=int,
        default=50,
        help="Minimum deduplicated assets required for 90s video in auto mode",
    )
    parser.add_argument(
        "--pace",
        choices=["relaxed", "balanced", "energetic"],
        default="energetic",
        help="Editing pace affecting average clip duration",
    )
    parser.add_argument("--title", default="Travel Highlights", help="Intro main title")
    parser.add_argument("--subtitle", default="", help="Intro subtitle")
    parser.add_argument(
        "--vision",
        choices=["gcp", "local"],
        default="gcp",
        help="Stage 2 vision backend (gcp=Cloud Vision API, local=OpenCV offline)",
    )
    parser.add_argument(
        "--director",
        choices=["gemini", "local"],
        default="gemini",
        help="Stage 3 director backend (gemini=Gemini API, local=heuristic offline)",
    )
    parser.add_argument(
        "--gemini-model",
        default="gemini-4-hydrogen",
        help="Primary Gemini model name for Stage 3 director (falls back 4 > 3.8 > 3.7 > 3.6 > 3.5)",
    )
    parser.add_argument(
        "--scenic-ratio",
        type=float,
        default=None,
        help="Target ratio (0.0 to 1.0) of pure scenic photos (no faces) in selected clips",
    )
    parser.add_argument(
        "--no-decision-curation",
        action="store_true",
        help="Disable Stage 2c gemini-decision-1 photo curation and junk filtering",
    )
    parser.add_argument(
        "--quotes",
        type=Path,
        default=None,
        help="Optional JSON file containing message board quotes (aligned with Firestore quotes)",
    )
    parser.add_argument(
        "--spots",
        type=Path,
        default=None,
        help="Optional JSON file containing trip POI coordinates (exported from trips/<tripId>/data.js)",
    )
    parser.add_argument(
        "--no-captions",
        action="store_true",
        help="Disable rendering quote captions on video frames (quotes still inform selection)",
    )
    parser.add_argument(
        "--geocode",
        action="store_true",
        help="Enable low-frequency OSM Nominatim reverse geocoding per location cluster centroid",
    )
    parser.add_argument(
        "--music-dir",
        type=Path,
        default=DEFAULT_MODULE_ROOT / "assets" / "music",
        help="Directory containing music_library.json and MP3 tracks",
    )
    parser.add_argument("--fps", type=int, default=30, help="Output video FPS")
    parser.add_argument("--env-file", type=Path, default=None, help="Optional path to .env file")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.scenic_ratio is not None and not (0.0 <= args.scenic_ratio <= 1.0):
        parser.error("--scenic-ratio must be between 0.0 and 1.0")
    if args.fps <= 0:
        parser.error("--fps must be greater than 0")
    if not (0 < args.min_assets_30s <= args.min_assets_60s <= args.min_assets_90s):
        parser.error("Asset thresholds must satisfy 0 < min_assets_30s <= min_assets_60s <= min_assets_90s")

    raw_duration = str(args.duration).strip().lower()
    if raw_duration == "auto":
        target_duration_sec: Optional[float] = None
    else:
        try:
            target_duration_sec = float(raw_duration)
        except ValueError:
            parser.error("--duration must be 'auto' or a positive number of seconds")
        if target_duration_sec <= 0:
            parser.error("--duration must be greater than 0")

    PipelineConfig.load_env(args.env_file)
    config = PipelineConfig(
        input_dir=args.input,
        output_dir=args.output,
        target_duration_sec=target_duration_sec,
        min_assets_30s=args.min_assets_30s,
        min_assets_60s=args.min_assets_60s,
        min_assets_90s=args.min_assets_90s,
        pace=args.pace,
        title=args.title,
        subtitle=args.subtitle,
        vision_backend=args.vision,
        director_backend=args.director,
        gemini_model=args.gemini_model,
        enable_decision_curation=not args.no_decision_curation,
        scenic_ratio=args.scenic_ratio,
        quotes_file=args.quotes,
        spots_file=args.spots,
        enable_captions=not args.no_captions,
        enable_geocode=args.geocode,
        music_dir=args.music_dir,
        fps=args.fps,
    )

    report = run_pipeline(config)
    if report.status == "deferred":
        print(f"[DEFERRED] {report.defer_reason}")
        print(
            f"           Raw: {report.total_raw_media}, Deduplicated: {report.deduplicated_candidates}, "
            f"Required: >= {report.required_min_assets}"
        )
        return 0

    print(f"[OK] Video rendered: {report.output_video_path}")
    print(f"     Duration: {report.actual_duration_sec}s (target: {report.target_duration_sec}s)")
    print(f"     Clips: {report.selected_clip_count} selected from {report.total_raw_media} raw files")
    print(f"     BGM: {report.music_used} (start @ {report.bgm_start_sec}s)")
    if report.music_credit:
        print(f"     Credit: {report.music_credit}")
    print(f"     EDL: {report.edl_path}")
    return 0
