from __future__ import annotations

import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from .config import PipelineConfig
from .duration import plan_duration, resolve_auto_duration
from .models import AudioPlan, MusicTrack, PipelineReport
from .stages.audio import analyze_audio_and_snap_edl
from .stages.director import GeminiDirector, LocalHeuristicDirector, load_music_library
from .stages.geo_context import (
    apply_quote_score_boost,
    attach_quotes_to_media,
    cluster_media_by_location,
    load_quotes_file,
    load_spots_file,
)
from .stages.loader import LocalFolderSource, MediaSource
from .stages.renderer import render_highlight_video
from .stages.vision import GCPVisionAnalyzer, LocalVisionAnalyzer, deduplicate_and_filter


def format_music_credit(track: Optional[MusicTrack]) -> str:
    """Format concise copyright/attribution string for video outro and reports."""
    if not track:
        return ""
    parts = [f"Music: {track.title}"]
    if track.artist:
        parts[0] = f"Music: {track.title} — {track.artist}"
    if track.license_note:
        parts.append(f"({track.license_note})")
    return " ".join(parts)


def _write_deferred_report(
    config: PipelineConfig,
    defer_reason: str,
    total_raw_media: int,
    deduplicated_candidates: int,
) -> PipelineReport:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = config.output_dir / f"report_deferred_{timestamp}.json"
    report = PipelineReport(
        status="deferred",
        defer_reason=defer_reason,
        total_raw_media=total_raw_media,
        deduplicated_candidates=deduplicated_candidates,
        required_min_assets=config.min_assets_30s,
        vision_backend=config.vision_backend,
        director_backend=config.director_backend,
    )
    report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report


def run_pipeline(
    config: PipelineConfig,
    media_source: Optional[MediaSource] = None,
) -> PipelineReport:
    """Execute the full 5-stage automated highlight video editing pipeline."""
    config.resolve_credentials()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    config.workspace_tmp_dir.mkdir(parents=True, exist_ok=True)
    run_tmp_dir = config.workspace_tmp_dir / f"run_{uuid.uuid4().hex[:8]}"
    run_tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Stage 1: Load and normalize media
        source = media_source or LocalFolderSource(config.input_dir)
        raw_items = source.load_media(run_tmp_dir)
        if not raw_items:
            if config.target_duration_sec is None:
                return _write_deferred_report(
                    config,
                    defer_reason=f"No media found in {config.input_dir} (0 < {config.min_assets_30s}); deferred to next trigger.",
                    total_raw_media=0,
                    deduplicated_candidates=0,
                )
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
                return _write_deferred_report(
                    config,
                    defer_reason=(
                        f"Insufficient deduplicated assets ({len(deduped)} < {config.min_assets_30s}); "
                        "deferred to next trigger."
                    ),
                    total_raw_media=len(raw_items),
                    deduplicated_candidates=len(deduped),
                )

        # Duration-driven candidate pool sizing
        duration_plan = plan_duration(
            target_duration_sec=target_duration,
            available_count=len(deduped),
            pace=config.pace,
        )

        # Load optional spots.json and quotes.json (explicit flag or auto-detected in input_dir)
        spots_path = config.spots_file or (config.input_dir / "spots.json")
        quotes_path = config.quotes_file or (config.input_dir / "quotes.json")
        spots = load_spots_file(spots_path)
        quotes = load_quotes_file(quotes_path)

        # Pre-attach quotes & geo clusters before pool pruning so quote/spot-rich items stay in pool
        pre_features: dict = {}
        pre_clusters = cluster_media_by_location(
            deduped,
            pre_features,
            spots=spots,
            radius_m=config.cluster_radius_m,
            enable_geocode=False,
        )
        pre_quotes_matched = attach_quotes_to_media(deduped, pre_features, quotes)

        # Keep top candidate_pool_size items prioritizing quote matches & sharpness before Cloud Vision
        if len(deduped) > duration_plan.candidate_pool_size:
            deduped_sorted = sorted(
                deduped,
                key=lambda m: (
                    1 if m.quote_text else 0,
                    1 if m.spot_name else 0,
                    precomputed.get(m.media_id, ("", 0.0))[1],
                ),
                reverse=True,
            )
            candidates = deduped_sorted[: duration_plan.candidate_pool_size]
            candidates.sort(key=lambda m: m.captured_at.timestamp() if m.captured_at else 0.0)
        else:
            candidates = deduped

        # Stage 2b: Visual feature extraction
        if config.vision_backend == "gcp":
            analyzer = GCPVisionAnalyzer(credentials_path=config.google_application_credentials)
        else:
            analyzer = LocalVisionAnalyzer()
        features_map = analyzer.analyze(candidates, precomputed)

        # Stage 2.5: Finalize geo clusters (with Vision landmarks + optional Nominatim) and quote score boosts
        geo_clusters = cluster_media_by_location(
            candidates,
            features_map,
            spots=spots,
            radius_m=config.cluster_radius_m,
            enable_geocode=config.enable_geocode,
            cache_path=config.workspace_tmp_dir / "geocode_cache.json",
        )
        apply_quote_score_boost(candidates, features_map)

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
            geo_clusters=geo_clusters,
            enable_captions=config.enable_captions,
        )

        # Stage 4: Audio climax & beat snapping
        audio_plan: Optional[AudioPlan] = None
        selected_track = next((m for m in music_library if m.music_id == edl.music_id), None)
        music_credit = format_music_credit(selected_track)
        if selected_track and selected_track.file_path and selected_track.file_path.exists():
            audio_plan = analyze_audio_and_snap_edl(
                edl, selected_track.file_path, music_credit=music_credit
            )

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
            music_artist=selected_track.artist if selected_track else "",
            music_license_note=selected_track.license_note if selected_track else "",
            music_credit=music_credit,
            bgm_start_sec=audio_plan.bgm_start_sec if audio_plan else 0.0,
            vision_backend=config.vision_backend,
            director_backend=config.director_backend,
            director_model_used=getattr(director, "last_model_used", config.gemini_model),
            scenic_ratio_requested=config.scenic_ratio,
            geo_clusters_count=len(geo_clusters) if geo_clusters else len(pre_clusters),
            quotes_matched_count=sum(1 for m in candidates if m.quote_text) or pre_quotes_matched,
            featured_landmarks=featured_landmarks,
        )
        report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        return report
    finally:
        shutil.rmtree(run_tmp_dir, ignore_errors=True)
