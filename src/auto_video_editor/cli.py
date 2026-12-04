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
        type=float,
        default=30.0,
        help="Target highlight video duration in seconds (controls how many assets are selected)",
    )
    parser.add_argument(
        "--pace",
        choices=["relaxed", "balanced", "energetic"],
        default="balanced",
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

    PipelineConfig.load_env(args.env_file)
    config = PipelineConfig(
        input_dir=args.input,
        output_dir=args.output,
        target_duration_sec=args.duration,
        pace=args.pace,
        title=args.title,
        subtitle=args.subtitle,
        vision_backend=args.vision,
        director_backend=args.director,
        gemini_model=args.gemini_model,
        scenic_ratio=args.scenic_ratio,
        music_dir=args.music_dir,
        fps=args.fps,
    )

    report = run_pipeline(config)
    print(f"[OK] Video rendered: {report.output_video_path}")
    print(f"     Duration: {report.actual_duration_sec}s (target: {report.target_duration_sec}s)")
    print(f"     Clips: {report.selected_clip_count} selected from {report.total_raw_media} raw files")
    print(f"     BGM: {report.music_used} (start @ {report.bgm_start_sec}s)")
    print(f"     EDL: {report.edl_path}")
    return 0
