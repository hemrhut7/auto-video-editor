from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from auto_video_editor.cli import main as cli_main
from auto_video_editor.config import PipelineConfig
from auto_video_editor.duration import plan_duration, resolve_auto_duration
from auto_video_editor.pipeline import run_pipeline


def test_duration_scales_clip_count():
    short_plan = plan_duration(target_duration_sec=15, available_count=50, pace="balanced")
    long_plan = plan_duration(target_duration_sec=60, available_count=50, pace="balanced")

    assert long_plan.target_clip_count > short_plan.target_clip_count
    assert short_plan.min_clips <= short_plan.target_clip_count <= short_plan.max_clips
    assert long_plan.min_clips <= long_plan.target_clip_count <= long_plan.max_clips


def test_pace_affects_clip_count():
    relaxed = plan_duration(target_duration_sec=30, available_count=50, pace="relaxed")
    energetic = plan_duration(target_duration_sec=30, available_count=50, pace="energetic")

    assert energetic.target_clip_count > relaxed.target_clip_count


def test_small_available_pool_caps_clip_count():
    plan = plan_duration(target_duration_sec=60, available_count=4, pace="balanced")
    assert plan.target_clip_count <= 4
    assert plan.max_clips <= 4
    assert plan.candidate_pool_size == 4


def test_resolve_auto_duration_tiers_and_defer():
    assert resolve_auto_duration(0) is None
    assert resolve_auto_duration(14) is None
    assert resolve_auto_duration(15) == 30.0
    assert resolve_auto_duration(29) == 30.0
    assert resolve_auto_duration(30) == 60.0
    assert resolve_auto_duration(49) == 60.0
    assert resolve_auto_duration(50) == 90.0
    assert resolve_auto_duration(120) == 90.0


def test_pipeline_defers_when_auto_duration_assets_insufficient(tmp_path: Path):
    input_dir = tmp_path / "photos"
    output_dir = tmp_path / "output"
    work_tmp = tmp_path / "tmp"
    input_dir.mkdir()

    # Create 5 visually distinct photos (< 15 default threshold)
    for i in range(5):
        rng = np.random.default_rng(100 + i)
        arr = rng.integers(0, 255, size=(300, 200, 3), dtype=np.uint8)
        img = Image.fromarray(arr)
        draw = ImageDraw.Draw(img)
        draw.rectangle([15 + i * 10, 20, 180, 260], outline=(255, 255, 255), width=5)
        img.save(input_dir / f"p_{i}.jpg", format="JPEG")

    config = PipelineConfig(
        input_dir=input_dir,
        output_dir=output_dir,
        target_duration_sec=None,
        vision_backend="local",
        director_backend="local",
        workspace_tmp_dir=work_tmp,
    )
    report = run_pipeline(config)

    assert report.status == "deferred"
    assert report.output_video_path is None
    assert report.deduplicated_candidates == 5
    assert report.required_min_assets == 15
    assert list(output_dir.glob("*.mp4")) == []
    assert len(list(output_dir.glob("report_*.json"))) == 1

    # CLI with default --duration auto also exits cleanly with code 0 when deferred
    exit_code = cli_main([
        "--input", str(input_dir),
        "--output", str(output_dir),
        "--vision", "local",
        "--director", "local",
    ])
    assert exit_code == 0
