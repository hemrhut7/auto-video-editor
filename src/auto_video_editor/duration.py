from __future__ import annotations

import math

from .config import PACE_AVG_SECONDS
from .models import DurationPlan, PaceType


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
    min_floor = max(1, min(available_count, max(3, math.floor(target_duration_sec / 4.5))))
    max_ceil = min(available_count, max(min_floor, math.ceil(target_duration_sec / 1.2)))

    target_clip_count = max(min_floor, min(available_count, raw_target))
    min_clips = max(1, min(target_clip_count, target_clip_count - 1))
    max_clips = min(available_count, max(target_clip_count, min(max_ceil, target_clip_count + 2)))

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
