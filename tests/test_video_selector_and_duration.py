from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

from auto_video_editor.config import DEFAULT_GEMINI_FALLBACK_CHAIN
from auto_video_editor.duration import plan_duration, plan_dynamic_duration
from auto_video_editor.models import (
    EDLClip,
    EditDecisionList,
    MediaItem,
    MusicTrack,
    VideoSegmentRecommendation,
    VisionFeatures,
)
from auto_video_editor.stages.director import GeminiDirector, _sanitize_edl
from auto_video_editor.stages.renderer import _build_video_subclip
from auto_video_editor.stages.video_selector import (
    VideoSegmentSelector,
    clamp_video_segment,
    compute_fallback_video_segment,
)


def test_unified_five_model_fallback_chain():
    assert DEFAULT_GEMINI_FALLBACK_CHAIN == [
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
    ]


def test_video_segment_selector_short_clip_retry_fallback_and_fail_open(tmp_path: Path):
    short_vid = tmp_path / "short.mp4"
    long_vid = tmp_path / "long.mp4"
    preview_mp4 = tmp_path / "preview.mp4"
    short_vid.write_bytes(b"short")
    long_vid.write_bytes(b"long")
    preview_mp4.write_bytes(b"preview-bytes")

    short_item = MediaItem(
        media_id="v_short",
        file_path=short_vid,
        media_type="video",
        width=720,
        height=1280,
        duration_sec=1.8,
    )
    long_item = MediaItem(
        media_id="v_long",
        file_path=long_vid,
        media_type="video",
        width=1280,
        height=720,
        duration_sec=12.0,
    )

    # 1. Short video (< 3.0s) skips API and picks full 0.0..1.8s
    feats = {}
    selector = VideoSegmentSelector(api_key="dummy", retry_delay_sec=0.0, max_retries=1)
    selector.analyze_videos([short_item], feats, tmp_path)
    assert feats["v_short"].recommended_start_sec == 0.0
    assert feats["v_short"].recommended_end_sec == 1.8
    assert feats["v_short"].video_highlight_reason == "short_clip_full"

    # 2. Persistent 503 on 4-hydrogen retries once then falls back to 3.8-flash
    calls = []

    def fake_gen(model, contents, config):
        calls.append(model)
        if model == "gemini-4-hydrogen":
            raise RuntimeError("503 UNAVAILABLE: overloaded")
        resp = MagicMock()
        resp.parsed = VideoSegmentRecommendation(start_sec=4.0, end_sec=8.5, highlight_reason="夕陽海浪笑聲")
        return resp

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = fake_gen

    with patch("google.genai.Client", return_value=mock_client), patch.object(
        selector, "_transcode_preview", return_value=preview_mp4
    ):
        feats2 = {}
        selector.analyze_videos([long_item], feats2, tmp_path)

    assert calls == ["gemini-4-hydrogen", "gemini-4-hydrogen", "gemini-3.8-flash"]
    assert feats2["v_long"].recommended_start_sec == 4.0
    assert feats2["v_long"].recommended_end_sec == 8.5
    assert feats2["v_long"].video_highlight_reason == "夕陽海浪笑聲"

    # 3. All models fail -> fail-open centered 4.5s segment
    calls_all_fail = []

    def fake_all_fail(model, contents, config):
        calls_all_fail.append(model)
        raise RuntimeError("429 RESOURCE_EXHAUSTED")

    mock_client.models.generate_content.side_effect = fake_all_fail
    with patch("google.genai.Client", return_value=mock_client), patch.object(
        selector, "_transcode_preview", return_value=preview_mp4
    ):
        feats3 = {}
        selector.analyze_videos([long_item], feats3, tmp_path)

    # 5 models x (1 + 1 retry) = 10 attempts
    assert len(calls_all_fail) == 10
    exp_s, exp_e = compute_fallback_video_segment(12.0)
    assert feats3["v_long"].recommended_start_sec == exp_s
    assert feats3["v_long"].recommended_end_sec == exp_e


def test_gemini_director_retries_503_before_fallback(tmp_path: Path):
    vid = tmp_path / "v.mp4"
    thumb = tmp_path / "v.jpg"
    vid.write_bytes(b"v")
    thumb.write_bytes(b"\xff\xd8\xff\xe0jpg")

    items = [
        MediaItem(
            media_id="v1",
            file_path=vid,
            thumbnail_path=thumb,
            media_type="video",
            width=1080,
            height=1920,
            duration_sec=10.0,
        )
    ]
    feats = {
        "v1": VisionFeatures(
            media_id="v1",
            recommended_start_sec=2.5,
            recommended_end_sec=7.0,
            video_highlight_reason="車站歡呼",
            overall_score=0.9,
        )
    }
    plan = plan_duration(target_duration_sec=4.5, available_count=1, pace="balanced")
    music = [MusicTrack(music_id="bgm_1", title="Zen", category="japanese", filename="zen.mp3")]
    fake_edl = EditDecisionList(
        title="旅途",
        subtitle="第一天",
        music_id="bgm_1",
        target_duration_sec=4.5,
        clips=[EDLClip(media_id="v1", media_type="video", start_sec=2.5, end_sec=7.0, duration_sec=4.5)],
    )

    called_models = []
    prompts_seen = []

    def fake_gen(model, contents, config):
        called_models.append(model)
        prompts_seen.append(contents[0])
        if len(called_models) == 1:
            raise RuntimeError("503 UNAVAILABLE")
        resp = MagicMock()
        resp.parsed = fake_edl
        return resp

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = fake_gen

    with patch("google.genai.Client", return_value=mock_client):
        director = GeminiDirector(api_key="dummy", model_name="gemini-4-hydrogen", retry_delay_sec=0.0, max_retries=1)
        edl = director.direct(items, feats, music, plan, "Trip", "Day 1")

    assert called_models == ["gemini-4-hydrogen", "gemini-4-hydrogen"]
    assert director.last_model_used == "gemini-4-hydrogen"
    assert director.model_chain == DEFAULT_GEMINI_FALLBACK_CHAIN
    assert "3.0～6.0 秒" in prompts_seen[0]
    assert '"recommended_start_sec": 2.5' in prompts_seen[0]
    assert edl.clips[0].duration_sec == 4.5


def test_dynamic_duration_planner_scheme_a_25_to_95(tmp_path: Path):
    # < 15 -> None (defer)
    small = [
        MediaItem(media_id=f"p{i}", file_path=tmp_path / f"p{i}.jpg", media_type="photo", width=100, height=100)
        for i in range(14)
    ]
    assert plan_dynamic_duration(small, {}) is None

    # 16 photos + 4 videos (each 5.0s recommended) -> natural total between 25s and 95s
    mixed = []
    feats = {}
    for i in range(16):
        mid = f"p{i}"
        mixed.append(MediaItem(media_id=mid, file_path=tmp_path / f"{mid}.jpg", media_type="photo", width=100, height=100))
        feats[mid] = VisionFeatures(media_id=mid, overall_score=0.6)
    for j in range(4):
        mid = f"v{j}"
        mixed.append(MediaItem(media_id=mid, file_path=tmp_path / f"{mid}.mp4", media_type="video", width=100, height=100, duration_sec=10.0))
        feats[mid] = VisionFeatures(media_id=mid, overall_score=0.9, recommended_start_sec=2.0, recommended_end_sec=7.0)

    plan_mixed = plan_dynamic_duration(mixed, feats, pace="balanced")
    assert plan_mixed is not None
    assert 25.0 <= plan_mixed.target_duration_sec <= 95.0
    # 20 items -> round(20 * 0.7) = 14 clips (4 videos x 5.0s + 10 photos x 2.2s = 42.0s)
    assert plan_mixed.target_clip_count == 14
    assert plan_mixed.target_duration_sec == 42.0

    # Large pool -> capped <= 95.0s
    huge = []
    huge_feats = {}
    for i in range(50):
        mid = f"hp{i}"
        huge.append(MediaItem(media_id=mid, file_path=tmp_path / f"{mid}.mp4", media_type="video", width=100, height=100, duration_sec=10.0))
        huge_feats[mid] = VisionFeatures(media_id=mid, overall_score=0.8, recommended_start_sec=0.0, recommended_end_sec=6.0)
    plan_huge = plan_dynamic_duration(huge, huge_feats, pace="balanced")
    assert plan_huge is not None
    assert plan_huge.target_duration_sec <= 95.0


def test_sanitize_edl_and_renderer_no_loop_short_video(tmp_path: Path):
    import cv2
    import numpy as np

    short_mp4 = tmp_path / "short_18.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(short_mp4), fourcc, 10.0, (180, 320))
    for _ in range(18):  # 1.8s at 10fps
        frame = np.full((320, 180, 3), 120, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    photo = tmp_path / "p1.jpg"
    photo.write_bytes(b"p")

    v_item = MediaItem(
        media_id="v_short",
        file_path=short_mp4,
        media_type="video",
        width=180,
        height=320,
        duration_sec=1.8,
        captured_at=datetime(2026, 12, 12, 10, 0, tzinfo=timezone.utc),
    )
    p_item = MediaItem(
        media_id="p1",
        file_path=photo,
        media_type="photo",
        width=180,
        height=320,
        captured_at=datetime(2026, 12, 12, 10, 5, tzinfo=timezone.utc),
    )
    edl = EditDecisionList(
        title="Test",
        subtitle="",
        music_id="none",
        target_duration_sec=26.8,
        clips=[
            EDLClip(media_id="v_short", media_type="video", start_sec=0.5, end_sec=5.0, duration_sec=4.5),
            EDLClip(media_id="p1", media_type="photo", duration_sec=2.0),
        ],
    )
    plan = plan_duration(target_duration_sec=26.8, available_count=2, pace="balanced")
    sanitized = _sanitize_edl(
        edl,
        {"v_short": v_item, "p1": p_item},
        {"v_short": VisionFeatures(media_id="v_short"), "p1": VisionFeatures(media_id="p1")},
        [],
        plan,
    )
    assert sanitized.clips[0].start_sec == 0.0
    assert sanitized.clips[0].end_sec == 1.8
    assert sanitized.clips[0].duration_sec == 1.8

    cleanup = []
    try:
        sub_clip, _audio = _build_video_subclip(
            v_item,
            EDLClip(media_id="v_short", media_type="video", start_sec=0.0, end_sec=1.8, duration_sec=5.0),
            target_w=180,
            target_h=320,
            cleanup_clips=cleanup,
        )
        # Never looped to 5.0s; retains actual ~1.8s duration
        assert sub_clip.duration <= 2.0
    finally:
        for c in cleanup:
            try:
                c.close()
            except Exception:
                pass

    # Long video allows natural short highlights (>= 0.5s technical floor) and caps at 6.0s
    assert clamp_video_segment(1.0, 2.0, 12.0) == (1.0, 2.0)
    assert clamp_video_segment(1.0, 1.2, 12.0) == (1.0, 1.5)
    assert clamp_video_segment(1.0, 9.0, 12.0) == (1.0, 7.0)
