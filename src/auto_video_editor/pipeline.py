from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

from .config import PipelineConfig
from .duration import plan_duration, resolve_auto_duration
from .models import AudioPlan, PipelineReport
from .stages.audio import analyze_audio_and_snap_edl
from .stages.director import GeminiDirector, LocalHeuristicDirector, load_music_library
from .stages.loader import LocalFolderSource, MediaSource
from .stages.renderer import render_highlight_video
from .stages.vision import GCPVisionAnalyzer, LocalVisionAnalyzer, deduplicate_and_filter


def run_pipeline(
    config: PipelineConfig,
    media_source: Optional[MediaSource] = None,
) -> PipelineReport:
    """Execute the full 5-stage automated highlight video editing pipeline."""
    config.resolve_credentials()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    config.workspace_tmp_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: Load and normalize media
    source = media_source or LocalFolderSource(config.input_dir)
    raw_items = source.load_media(config.workspace_tmp_dir)
    if not raw_items:
        if config.target_duration_sec is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            report_path = config.output_dir / f"report_deferred_{timestamp}.json"
            report = PipelineReport(
                status="deferred",
                defer_reason=f"No media found in {config.input_dir} (0 < {config.min_assets_30s}); deferred to next trigger.",
                total_raw_media=0,
                deduplicated_candidates=0,
                required_min_assets=config.min_assets_30s,
                vision_backend=config.vision_backend,
                director_backend=config.director_backend,
            )
            report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
            return report
        raise RuntimeError(f"No supported photos or videos found in: {config.input_dir}")

    # Stage 2a: Pre-filter deduplication & blur removal
    deduped, precomputed = deduplicate_and_filter(raw_items, min_keep=min(3, len(raw_items)))

    # Resolve target duration (auto: 30s / 60s / 90s or defer if below threshold)
    target_duration = config.target_duration_sec
    if target_duration is None:
        target_duration = resolve_auto_duration(
            available_count=len(deduped),
            min_assets_30s=config.min_assets_30s,
            min_assets_60s=config.min_assets_60s,
            min_assets_90s=config.min_assets_90s,
        )
        if target_duration is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            report_path = config.output_dir / f"report_deferred_{timestamp}.json"
            report = PipelineReport(
                status="deferred",
                defer_reason=(
                    f"Insufficient deduplicated assets ({len(deduped)} < {config.min_assets_30s}); "
                    "deferred to next trigger."
                ),
                total_raw_media=len(raw_items),
                deduplicated_candidates=len(deduped),
                required_min_assets=config.min_assets_30s,
                vision_backend=config.vision_backend,
                director_backend=config.director_backend,
            )
            report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
            return report

    # Duration-driven candidate pool sizing
    duration_plan = plan_duration(
        target_duration_sec=target_duration,
        available_count=len(deduped),
        pace=config.pace,
    )

    # Keep top candidate_pool_size items by sharpness before calling Cloud Vision
    if len(deduped) > duration_plan.candidate_pool_size:
        deduped_sorted = sorted(
            deduped,
            key=lambda m: precomputed.get(m.media_id, ("", 0.0))[1],
            reverse=True,
        )
        candidates = deduped_sorted[: duration_plan.candidate_pool_size]
        candidates.sort(key=lambda m: m.captured_at.timestamp() if m.captured_at else 0.0)
    else:
        candidates = deduped

    # Stage 2b: Visual feature extraction
    if config.vision_backend == "gcp":
        analyzer = GCPVisionAnalyzer()
    else:
        analyzer = LocalVisionAnalyzer()
    features_map = analyzer.analyze(candidates, precomputed)

    # Stage 3: AI Director EDL generation
    music_library = load_music_library(config.music_dir)
    if config.director_backend == "gemini":
        director = GeminiDirector(
            api_key=config.gemini_api_key or "",
            model_name=config.gemini_model,
        )
    else:
        director = LocalHeuristicDirector()

    edl = director.direct(
        candidates=candidates,
        features=features_map,
        music_library=music_library,
        duration_plan=duration_plan,
        title=config.title,
        subtitle=config.subtitle,
        scenic_ratio=config.scenic_ratio,
    )

    # Stage 4: Audio climax & beat snapping
    audio_plan: Optional[AudioPlan] = None
    selected_track = next((m for m in music_library if m.music_id == edl.music_id), None)
    if selected_track and selected_track.file_path and selected_track.file_path.exists():
        audio_plan = analyze_audio_and_snap_edl(edl, selected_track.file_path)

    # Stage 5: Render 1080x1920 highlight video
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    video_path = config.output_dir / f"Highlight_{timestamp}.mp4"
    edl_path = config.output_dir / f"edl_{timestamp}.json"
    report_path = config.output_dir / f"report_{timestamp}.json"

    media_map = {m.media_id: m for m in candidates}
    actual_duration = render_highlight_video(
        edl=edl,
        media_map=media_map,
        features_map=features_map,
        audio_plan=audio_plan,
        output_path=video_path,
        target_w=config.width,
        target_h=config.height,
        fps=config.fps,
        font_path=config.font_path,
    )

    edl_path.write_text(edl.model_dump_json(indent=2), encoding="utf-8")

    featured_landmarks = sorted(
        {c.landmark_label for c in edl.clips if c.landmark_label}
    )
    report = PipelineReport(
        status="rendered",
        output_video_path=video_path.resolve(),
        edl_path=edl_path.resolve(),
        target_duration_sec=target_duration,
        actual_duration_sec=round(actual_duration, 3),
        total_raw_media=len(raw_items),
        deduplicated_candidates=len(deduped),
        required_min_assets=config.min_assets_30s,
        selected_clip_count=len(edl.clips),
        music_used=selected_track.title if selected_track else "none",
        bgm_start_sec=audio_plan.bgm_start_sec if audio_plan else 0.0,
        vision_backend=config.vision_backend,
        director_backend=config.director_backend,
        director_model_used=getattr(director, "last_model_used", config.gemini_model),
        scenic_ratio_requested=config.scenic_ratio,
        featured_landmarks=featured_landmarks,
    )
    report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report
