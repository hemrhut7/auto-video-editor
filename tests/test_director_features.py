from pathlib import Path
from unittest.mock import MagicMock, patch

from auto_video_editor.duration import plan_duration
from auto_video_editor.models import (
    EDLClip,
    EditDecisionList,
    MediaItem,
    MusicTrack,
    VisionFeatures,
)
from auto_video_editor.stages.director import GeminiDirector, LocalHeuristicDirector


def _make_candidates(n_scenic: int, n_people: int, tmp_path: Path):
    items = []
    feats = {}
    for i in range(n_scenic):
        mid = f"scenic_{i}"
        items.append(MediaItem(media_id=mid, file_path=tmp_path / f"{mid}.jpg", media_type="photo", width=1080, height=1920))
        feats[mid] = VisionFeatures(media_id=mid, face_count=0, overall_score=0.8 - i * 0.01)
    for i in range(n_people):
        mid = f"people_{i}"
        items.append(MediaItem(media_id=mid, file_path=tmp_path / f"{mid}.jpg", media_type="photo", width=1080, height=1920))
        feats[mid] = VisionFeatures(media_id=mid, face_count=2, joy_score=0.9, overall_score=0.9 - i * 0.01)
    return items, feats


def test_local_director_honors_scenic_ratio(tmp_path: Path):
    items, feats = _make_candidates(6, 6, tmp_path)
    plan = plan_duration(target_duration_sec=22, available_count=len(items), pace="balanced")
    director = LocalHeuristicDirector()

    edl = director.direct(
        candidates=items,
        features=feats,
        music_library=[],
        duration_plan=plan,
        title="Test",
        subtitle="",
        scenic_ratio=0.5,
    )
    scenic_selected = sum(1 for c in edl.clips if c.media_id.startswith("scenic_"))
    people_selected = sum(1 for c in edl.clips if c.media_id.startswith("people_"))

    assert scenic_selected == round(len(edl.clips) * 0.5)
    assert people_selected == len(edl.clips) - scenic_selected


def test_gemini_director_fallback_chain(tmp_path: Path):
    img_path = tmp_path / "a.jpg"
    img_path.write_bytes(b"\xff\xd8\xff\xe0test")
    items = [MediaItem(media_id="m1", file_path=img_path, media_type="photo", width=1080, height=1920, thumbnail_path=img_path)]
    feats = {"m1": VisionFeatures(media_id="m1", face_count=0, overall_score=0.8)}
    plan = plan_duration(target_duration_sec=4.0, available_count=1, pace="balanced")
    music = [MusicTrack(music_id="bgm_1", title="Zen", category="japanese", filename="zen.mp3")]

    fake_edl = EditDecisionList(
        title="Trip",
        subtitle="Kyoto",
        music_id="bgm_1",
        target_duration_sec=4.0,
        clips=[EDLClip(media_id="m1", duration_sec=4.0)],
    )

    called_models = []

    def fake_generate_content(model, contents, config):
        called_models.append(model)
        if model == "gemini-4-hydrogen":
            raise RuntimeError("model unavailable")
        resp = MagicMock()
        resp.parsed = fake_edl
        return resp

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = fake_generate_content

    with patch("google.genai.Client", return_value=mock_client):
        director = GeminiDirector(
            api_key="dummy-key",
            model_name="gemini-4-hydrogen",
            fallback_models=["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.5-flash"],
            retry_delay_sec=0.0,
        )
        edl = director.direct(items, feats, music, plan, "Trip", "Kyoto", scenic_ratio=0.5)

    assert called_models == ["gemini-4-hydrogen", "gemini-4-hydrogen", "gemini-3.8-flash"]
    assert director.last_model_used == "gemini-3.8-flash"
    assert len(edl.clips) == 1


def test_deterministic_place_title_and_date_subtitle(tmp_path: Path):
    from datetime import datetime, timezone
    from auto_video_editor.models import EDLClip
    from auto_video_editor.stages.director import _sanitize_edl

    img = tmp_path / "p.jpg"
    img.write_bytes(b"\xff\xd8\xff\xe0test")

    # 1. Single day + multiple distinct places -> "地點1 · 地點2 · 地點3", subtitle "YYYY/MM/DD"
    items_1 = {
        "m1": MediaItem(media_id="m1", file_path=img, media_type="photo", width=100, height=100, spot_name="網走", captured_at=datetime(2026, 12, 8, 9, 0, tzinfo=timezone.utc)),
        "m2": MediaItem(media_id="m2", file_path=img, media_type="photo", width=100, height=100, spot_name="網走", captured_at=datetime(2026, 12, 8, 11, 0, tzinfo=timezone.utc)),
        "m3": MediaItem(media_id="m3", file_path=img, media_type="photo", width=100, height=100, spot_name="旭川", captured_at=datetime(2026, 12, 8, 14, 0, tzinfo=timezone.utc)),
        "m4": MediaItem(media_id="m4", file_path=img, media_type="photo", width=100, height=100, spot_name="札幌", captured_at=datetime(2026, 12, 8, 18, 0, tzinfo=timezone.utc)),
    }
    edl_1 = EditDecisionList(
        title="AI 亂寫的詩意標題",
        subtitle="亂寫副標題",
        music_id="none",
        target_duration_sec=8.8,
        clips=[EDLClip(media_id=mid, duration_sec=2.2) for mid in ("m1", "m2", "m3", "m4")],
    )
    plan = plan_duration(target_duration_sec=8.8, available_count=4, pace="balanced")
    san_1 = _sanitize_edl(edl_1, items_1, {}, [], plan)
    assert san_1.title == "網走 · 旭川 · 札幌"
    assert san_1.subtitle == "2026/12/08"

    # 2. Multi-day same year + > 3 long places -> trimmed to 2 endpoints (> 20 chars) + "YYYY/MM/DD - MM/DD"
    items_2 = {
        "a": MediaItem(media_id="a", file_path=img, media_type="photo", width=100, height=100, spot_name="高松中央商店街", captured_at=datetime(2026, 12, 16, 10, 0, tzinfo=timezone.utc)),
        "b": MediaItem(media_id="b", file_path=img, media_type="photo", width=100, height=100, spot_name="小豆島橄欖公園", captured_at=datetime(2026, 12, 17, 10, 0, tzinfo=timezone.utc)),
        "c": MediaItem(media_id="c", file_path=img, media_type="photo", width=100, height=100, spot_name="金刀比羅宮表參道", captured_at=datetime(2026, 12, 18, 10, 0, tzinfo=timezone.utc)),
        "d": MediaItem(media_id="d", file_path=img, media_type="photo", width=100, height=100, spot_name="屋島展望台", captured_at=datetime(2026, 12, 19, 10, 0, tzinfo=timezone.utc)),
    }
    edl_2 = EditDecisionList(
        title="fallback",
        subtitle="fallback",
        music_id="none",
        target_duration_sec=8.8,
        clips=[EDLClip(media_id=mid, duration_sec=2.2) for mid in ("a", "b", "c", "d")],
    )
    san_2 = _sanitize_edl(edl_2, items_2, {}, [], plan)
    assert san_2.title == "高松中央商店街 · 屋島展望台"
    assert san_2.subtitle == "2026/12/16 - 12/19"

    # 3. Cross-year + missing place labels -> fallback title + "YYYY/MM/DD - YYYY/MM/DD"
    items_3 = {
        "x": MediaItem(media_id="x", file_path=img, media_type="photo", width=100, height=100, captured_at=datetime(2026, 12, 31, 20, 0, tzinfo=timezone.utc)),
        "y": MediaItem(media_id="y", file_path=img, media_type="photo", width=100, height=100, captured_at=datetime(2027, 1, 2, 10, 0, tzinfo=timezone.utc)),
    }
    edl_3 = EditDecisionList(
        title="新年旅程",
        subtitle="",
        music_id="none",
        target_duration_sec=4.4,
        clips=[EDLClip(media_id="x", duration_sec=2.2), EDLClip(media_id="y", duration_sec=2.2)],
    )
    san_3 = _sanitize_edl(edl_3, items_3, {}, [], plan)
    assert san_3.title == "新年旅程"
    assert san_3.subtitle == "2026/12/31 - 2027/01/02"

    # 4. Missing captured_at -> normalize fallback_subtitle ISO range
    items_4 = {
        "n1": MediaItem(media_id="n1", file_path=img, media_type="photo", width=100, height=100, spot_name="栗林公園"),
    }
    edl_4 = EditDecisionList(
        title="",
        subtitle="",
        music_id="none",
        target_duration_sec=2.2,
        clips=[EDLClip(media_id="n1", duration_sec=2.2)],
    )
    san_4 = _sanitize_edl(edl_4, items_4, {}, [], plan, fallback_subtitle="2026-12-16 ~ 2026-12-18")
    assert san_4.title == "栗林公園"
    assert san_4.subtitle == "2026/12/16 - 12/18"
