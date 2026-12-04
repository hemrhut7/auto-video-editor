from auto_video_editor.duration import plan_duration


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
