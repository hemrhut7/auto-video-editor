from __future__ import annotations

import math
from typing import Optional

from .config import PACE_AVG_SECONDS
from .models import DurationPlan, MediaItem, PaceType, VisionFeatures
from .stages.video_selector import compute_fallback_video_segment


def resolve_auto_duration(
    available_count: int,
    min_assets_30s: int = 15,
    min_assets_60s: int = 30,
    min_assets_90s: int = 50,
) -> Optional[float]:
    """
    Determine target highlight duration (30s, 60s, or 90s) from deduplicated asset count.
    Returns None if available_count is below min_assets_30s (signal to defer to next trigger).
    """
    if available_count >= min_assets_90s:
        return 90.0
    if available_count >= min_assets_60s:
        return 60.0
    if available_count >= min_assets_30s:
        return 30.0
    return None


def plan_duration(
    target_duration_sec: float,
    available_count: int,
    pace: PaceType = "balanced",
) -> DurationPlan:
    """Compute target clip count and candidate pool size from desired video length."""
    if target_duration_sec <= 0:
        raise ValueError("target_duration_sec must be greater than 0")
    if available_count <= 0:
        raise ValueError("available_count must be greater than 0")

    avg_clip_sec = PACE_AVG_SECONDS[pace]
    raw_target = max(1, round(target_duration_sec / avg_clip_sec))
    min_floor = min(available_count, max(3, math.floor(target_duration_sec / 4.5)))
    max_ceil = min(available_count, max(min_floor, math.ceil(target_duration_sec / 1.2)))

    target_clip_count = max(min_floor, min(available_count, raw_target))
    min_clips = max(1, target_clip_count - 1)
    max_clips = max(target_clip_count, min(max_ceil, target_clip_count + 2))

    candidate_pool_size = min(available_count, max(30, math.ceil(target_clip_count * 2.5)))

    return DurationPlan(
        target_duration_sec=float(target_duration_sec),
        pace=pace,
        avg_clip_sec=avg_clip_sec,
        target_clip_count=target_clip_count,
        min_clips=min_clips,
        max_clips=max_clips,
        candidate_pool_size=candidate_pool_size,
    )


def resolve_day_scaled_duration_bounds(
    days: int,
    available_count: int,
    *,
    seconds_per_day: float = 18.0,
    variance_ratio: float = 0.20,
    baseline_assets_per_day: float = 12.0,
) -> tuple[float, float, float]:
    """
    Compute (desired_sec, min_sec, max_sec) from trip day count and deduplicated asset density.
    Base = max(1, days) * seconds_per_day (no hard upper cap).
    Density adjusts linearly within [-variance_ratio, +variance_ratio] around baseline_assets_per_day.
    """
    effective_days = max(1, int(days))
    base_sec = float(effective_days) * float(seconds_per_day)
    var = max(0.0, min(0.5, float(variance_ratio)))
    min_sec = round(base_sec * (1.0 - var), 2)
    max_sec = round(base_sec * (1.0 + var), 2)
    baseline = max(1.0, float(baseline_assets_per_day))
    density = max(0.0, float(available_count)) / float(effective_days)
    factor = max(-1.0, min(1.0, (density - baseline) / baseline))
    desired_sec = round(base_sec * (1.0 + factor * var), 2)
    desired_sec = round(min(max_sec, max(min_sec, desired_sec)), 2)
    return desired_sec, min_sec, max_sec


def plan_dynamic_duration(
    candidates: list[MediaItem],
    features: dict[str, VisionFeatures],
    pace: PaceType = "balanced",
    min_assets: int = 10,
    min_duration_sec: float = 14.4,
    max_duration_sec: float = 21.6,
    estimated_map_transitions: int = 0,
    target_hint_sec: Optional[float] = None,
) -> Optional[DurationPlan]:
    """
    Day-scaled dynamic duration planner:
    Sizes clip count to target_hint_sec (or candidate pool), then sums photo pace durations +
    planned video segment lengths + map transitions within [min_duration_sec, max_duration_sec].
    """
    n = len(candidates)
    if n < min_assets:
        return None

    avg_clip_sec = PACE_AVG_SECONDS[pace]
    if target_hint_sec is not None and target_hint_sec > 0:
        desired_clips = max(3, round(float(target_hint_sec) / avg_clip_sec))
        target_clip_count = min(n, desired_clips)
    else:
        max_clips_by_dur = max(12, math.ceil(float(max_duration_sec) / max(1.0, avg_clip_sec)))
        target_clip_count = max(min(12, n), min(min(max_clips_by_dur, n), round(n * 0.7)))

    def _item_score(m: MediaItem) -> float:
        feat = features.get(m.media_id)
        return float(feat.overall_score) if feat else 0.5

    def _item_dur(m: MediaItem) -> float:
        if m.media_type != "video":
            return avg_clip_sec
        feat = features.get(m.media_id)
        if (
            feat is not None
            and feat.recommended_start_sec is not None
            and feat.recommended_end_sec is not None
            and feat.recommended_end_sec > feat.recommended_start_sec
        ):
            return float(feat.recommended_end_sec - feat.recommended_start_sec)
        s, e = compute_fallback_video_segment(m.duration_sec)
        return max(0.1, e - s)

    ranked = sorted(candidates, key=_item_score, reverse=True)
    selected = ranked[:target_clip_count]
    maps_budget = max(0, int(estimated_map_transitions)) * 2.2

    def _total_sec(pool: list[MediaItem]) -> float:
        return sum(_item_dur(m) for m in pool) + maps_budget

    # Trim lowest-scoring photos first if natural sum exceeds max_duration_sec
    min_keep_floor = min(len(selected), max(3, math.floor(float(min_duration_sec) / 4.5)))
    while _total_sec(selected) > max_duration_sec and len(selected) > min_keep_floor:
        photo_idx = None
        for idx in range(len(selected) - 1, -1, -1):
            if selected[idx].media_type != "video":
                photo_idx = idx
                break
        if photo_idx is not None:
            selected.pop(photo_idx)
        else:
            selected.pop()

    final_count = len(selected)
    raw_total = _total_sec(selected)
    if target_hint_sec is not None and target_hint_sec > 0:
        blended = (raw_total * 0.5) + (float(target_hint_sec) * 0.5)
        target_duration_sec = round(min(max_duration_sec, max(min_duration_sec, blended)), 2)
    else:
        target_duration_sec = round(min(max_duration_sec, max(min_duration_sec, raw_total)), 2)

    min_clips = max(1, final_count - 1)
    max_clips = min(n, max(final_count, final_count + 2))
    candidate_pool_size = min(n, max(30, math.ceil(final_count * 2.5)))

    return DurationPlan(
        target_duration_sec=target_duration_sec,
        pace=pace,
        avg_clip_sec=avg_clip_sec,
        target_clip_count=final_count,
        min_clips=min_clips,
        max_clips=max_clips,
        candidate_pool_size=candidate_pool_size,
    )
