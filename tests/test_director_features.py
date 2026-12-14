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
