from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image, ImageDraw

from auto_video_editor.config import PipelineConfig
from auto_video_editor.duration import plan_duration
from auto_video_editor.models import EDLClip, EditDecisionList, MediaItem, MusicTrack, VisionFeatures
from auto_video_editor.pipeline import run_pipeline
from auto_video_editor.stages.decision_curator import (
    DECISION_MODEL,
    DecisionCurator,
    classify_and_score_answers,
)
from auto_video_editor.stages.director import GeminiDirector


def _write_distinct_photo(path: Path, seed: int) -> None:
    arr = np.full((160, 160, 3), 240, dtype=np.uint8)
    bg_r = (seed * 53) % 180 + 40
    bg_g = (seed * 97) % 180 + 40
    bg_b = (seed * 151) % 180 + 40
    arr[:, :] = (bg_r, bg_g, bg_b)
    # Deterministic geometric grid bit-pattern from seed so pHashes differ strongly
    for idx in range(16):
        if (seed >> idx) & 1:
            row, col = divmod(idx, 4)
            r0, r1 = row * 40, (row + 1) * 40
            c0, c1 = col * 40, (col + 1) * 40
            arr[r0:r1, c0:c1] = (255 - bg_r, 255 - bg_g, 255 - bg_b)
    img = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)
    x0 = (seed * 19) % 90 + 10
    y0 = (seed * 31) % 90 + 10
    draw.ellipse([x0, y0, x0 + 42, y0 + 42], fill=(255, 210, 40), outline=(10, 10, 10), width=3)
    img.save(path, format="JPEG", quality=92)


def test_classify_and_score_answers_category_weights():
    # People photo: 0.35 * composition + 0.20 * human_emotion + 0.45 * travel_representativeness
    people_res = classify_and_score_answers(
        {
            "is_memorable_travel_photo": {"noul": 0.92},
            "is_people_photo": {"noul": 0.85},
            "is_food_photo": {"noul": 0.05},
            "composition_aesthetics": {"score": 4},       # 100
            "human_emotion": {"score": 2},                # 50
            "travel_representativeness": {"score": 3},    # 75
        }
    )
    assert people_res["photo_category"] == "people"
    # 100*0.35 + 50*0.20 + 75*0.45 = 35 + 10 + 33.75 = 78.75 -> 78.8
    assert people_res["decision_score"] == 78.8

    # Scenic photo: 0.50 * composition + 0.50 * travel_representativeness (human_emotion ignored)
    scenic_res = classify_and_score_answers(
        {
            "is_memorable_travel_photo": {"noul": 0.88},
            "is_people_photo": {"noul": 0.1},
            "is_food_photo": {"noul": 0.05},
            "composition_aesthetics": {"score": 4},       # 100
            "human_emotion": {"score": 0},                # 0 (should not drag scenic score down)
            "travel_representativeness": {"score": 2},    # 50
        }
    )
    assert scenic_res["photo_category"] == "scenic"
    assert scenic_res["decision_score"] == 75.0

    # Food photo: 0.45 * composition + 0.55 * travel_representativeness
    food_res = classify_and_score_answers(
        {
            "is_memorable_travel_photo": {"noul": 0.80},
            "is_people_photo": {"noul": 0.10},
            "is_food_photo": {"noul": 0.90},
            "composition_aesthetics": {"score": 2},       # 50
            "human_emotion": {"score": 0},
            "travel_representativeness": {"score": 4},    # 100
        }
    )
    assert food_res["photo_category"] == "food"
    # 50*0.45 + 100*0.55 = 22.5 + 55.0 = 77.5
    assert food_res["decision_score"] == 77.5

    # Junk photo: memorable < 0.45
    junk_res = classify_and_score_answers(
        {
            "is_memorable_travel_photo": {"noul": 0.22},
            "is_people_photo": {"noul": 0.0},
            "is_food_photo": {"noul": 0.0},
            "composition_aesthetics": {"score": 4},
            "human_emotion": {"score": 0},
            "travel_representativeness": {"score": 1},
        }
    )
    assert junk_res["photo_category"] == "junk"
    assert junk_res["decision_score"] == 0.0

    empty_res = classify_and_score_answers(None)
    assert empty_res["scored"] is False


def test_decision_curator_curate_retry_and_fail_open(tmp_path: Path):
    p_scenic = tmp_path / "scenic.jpg"
    p_junk = tmp_path / "receipt.jpg"
    p_fail = tmp_path / "fail.jpg"
    _write_distinct_photo(p_scenic, seed=1)
    _write_distinct_photo(p_junk, seed=2)
    _write_distinct_photo(p_fail, seed=3)

    items = [
        MediaItem(media_id="m_scenic", file_path=p_scenic, thumbnail_path=p_scenic, media_type="photo", width=160, height=160),
        MediaItem(media_id="m_junk", file_path=p_junk, thumbnail_path=p_junk, media_type="photo", width=160, height=160),
        MediaItem(media_id="m_fail", file_path=p_fail, thumbnail_path=p_fail, media_type="photo", width=160, height=160),
    ]
    features = {
        m.media_id: VisionFeatures(media_id=m.media_id, overall_score=0.5)
        for m in items
    }

    call_counts = {"m1": 0, "m2": 0, "m3": 0}
    seen_payloads = []

    def fake_request(payload):
        seen_payloads.append(payload)
        idx = len(seen_payloads)
        if idx == 1:
            call_counts["m1"] += 1
            return 429, "TPM exceeded"
        if idx == 2:
            call_counts["m1"] += 1
            return 200, {
                "answers": {
                    "is_memorable_travel_photo": {"noul": 0.9},
                    "is_people_photo": {"noul": 0.05},
                    "is_food_photo": {"noul": 0.05},
                    "composition_aesthetics": {"score": 4},
                    "human_emotion": {"score": 0},
                    "travel_representativeness": {"score": 4},
                }
            }
        if idx == 3:
            call_counts["m2"] += 1
            return 200, {
                "answers": {
                    "is_memorable_travel_photo": {"noul": 0.15},
                    "is_people_photo": {"noul": 0.0},
                    "is_food_photo": {"noul": 0.0},
                    "composition_aesthetics": {"score": 3},
                    "human_emotion": {"score": 0},
                    "travel_representativeness": {"score": 0},
                }
            }
        # m_fail -> 503 twice -> fail-open
        call_counts["m3"] += 1
        return 503, "Service Unavailable"

    curator = DecisionCurator(
        api_key="dummy-key",
        concurrency=1,
        retry_delay_sec=0.0,
        request_fn=fake_request,
    )
    kept, junk = curator.curate(items, features)

    assert call_counts == {"m1": 2, "m2": 1, "m3": 2}
    assert [m.media_id for m in kept] == ["m_scenic", "m_fail"]
    assert [m.media_id for m in junk] == ["m_junk"]
    assert features["m_scenic"].photo_category == "scenic"
    assert features["m_scenic"].decision_score == 100.0
    assert features["m_scenic"].overall_score == 1.0
    assert features["m_junk"].photo_category == "junk"
    assert features["m_junk"].overall_score == 0.0
    # m_fail failed open with original baseline score preserved
    assert features["m_fail"].photo_category == ""
    assert features["m_fail"].overall_score == 0.5


def test_decision_curator_recommend_scenic_ratio(tmp_path: Path):
    items = [
        MediaItem(media_id="p1", file_path=tmp_path / "1.jpg", media_type="photo", width=100, height=100),
        MediaItem(media_id="s1", file_path=tmp_path / "2.jpg", media_type="photo", width=100, height=100),
        MediaItem(media_id="f1", file_path=tmp_path / "3.jpg", media_type="photo", width=100, height=100),
    ]
    feats = {
        "p1": VisionFeatures(media_id="p1", photo_category="people", decision_score=65.0),
        "s1": VisionFeatures(media_id="s1", photo_category="scenic", decision_score=95.0),
        "f1": VisionFeatures(media_id="f1", photo_category="food", decision_score=85.0),
    }

    captured = {}

    def fake_request(payload):
        captured["payload"] = payload
        return 200, {
            "answers": {
                "ratio_people_heavy": {"noul": 0.12},
                "ratio_balanced": {"noul": 0.44},
                "ratio_scenic_heavy": {"noul": 0.89},
            }
        }

    curator = DecisionCurator(api_key="dummy-key", retry_delay_sec=0.0, request_fn=fake_request)
    ratio = curator.recommend_scenic_ratio(items, feats)
    assert ratio == 0.70
    assert "scenic: 1 items (avg_score=95.0/100" in captured["payload"]["input"][0]["text"]


def test_decision_curator_429_switches_to_paid_fallback_key():
    seen_calls: list[tuple[str, str]] = []

    curator = DecisionCurator(
        api_key="free-key",
        fallback_api_key="paid-key",
        retry_delay_sec=0.0,
    )

    def fake_send(payload, *, api_key=None):
        model = str(payload.get("model") or "")
        seen_calls.append((model, str(api_key)))
        if api_key == "free-key":
            return 429, "Free tier TPM exceeded"
        return 200, {"answers": {"ratio_balanced": {"noul": 0.9}}}

    curator._send_http_post = fake_send  # type: ignore[method-assign]
    r1 = curator._call_decision_api([{"type": "text", "text": "a"}], {"q": {"type": "noul", "question": "ok?"}})
    r2 = curator._call_decision_api([{"type": "text", "text": "b"}], {"q": {"type": "noul", "question": "ok?"}})
    assert r1 is not None and r2 is not None
    # First call: free decision-2 (429) -> free decision-1 (429) -> paid decision-2 (200); second call stays on paid decision-2
    assert seen_calls == [
        ("gemini-decision-2", "free-key"),
        ("gemini-decision-1", "free-key"),
        ("gemini-decision-2", "paid-key"),
        ("gemini-decision-2", "paid-key"),
    ]


def test_pipeline_strict_junk_filtering_and_defer(tmp_path: Path):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()

    # 16 distinct images so pre-filter passes min_assets_30s=15, then 3 junk filtered -> 13 < 15 -> deferred!
    for i in range(16):
        img_path = input_dir / f"img_{i:02d}.jpg"
        _write_distinct_photo(img_path, seed=100 + i * 7)

    junk_names = {"img_02", "img_07", "img_12"}

    def fake_request(payload):
        if payload["input"][0]["type"] == "text":
            return 200, {"answers": {"ratio_balanced": {"noul": 0.8}}}
        return 200, {
            "answers": {
                "is_memorable_travel_photo": {"noul": 0.9},
                "is_people_photo": {"noul": 0.1},
                "is_food_photo": {"noul": 0.0},
                "composition_aesthetics": {"score": 3},
                "human_emotion": {"score": 0},
                "travel_representativeness": {"score": 3},
            }
        }

    class StubCurator(DecisionCurator):
        def _evaluate_single_item(self, item: MediaItem):
            if item.file_path.stem in junk_names:
                return classify_and_score_answers({"is_memorable_travel_photo": {"noul": 0.2}})
            return super()._evaluate_single_item(item)

    curator = StubCurator(api_key="dummy-key", concurrency=1, retry_delay_sec=0.0, request_fn=fake_request)
    cfg = PipelineConfig(
        input_dir=input_dir,
        output_dir=output_dir,
        target_duration_sec=None,
        min_assets_30s=15,
        min_assets_60s=30,
        min_assets_90s=50,
        vision_backend="local",
        director_backend="local",
        enable_decision_curation=True,
        gemini_api_key="dummy-key",
    )

    report = run_pipeline(cfg, decision_curator=curator)
    assert report.status == "deferred"
    assert report.decision_curation_enabled is True
    assert report.decision_junk_filtered_count == 3
    assert "13 < 15" in report.defer_reason
    assert "filtering 3 non-memorable assets" in report.defer_reason


def test_gemini_director_soft_ratio_and_decision_metadata(tmp_path: Path):
    img_path = tmp_path / "a.jpg"
    _write_distinct_photo(img_path, seed=7)
    items = [
        MediaItem(
            media_id="m1",
            file_path=img_path,
            media_type="photo",
            width=160,
            height=160,
            captured_at=datetime(2026, 12, 12, 10, 0, tzinfo=timezone.utc),
            thumbnail_path=img_path,
        )
    ]
    feats = {
        "m1": VisionFeatures(
            media_id="m1",
            face_count=1,
            photo_category="people",
            decision_score=84.5,
            decision_dim_scores={"composition_aesthetics": 100.0},
            overall_score=0.845,
        )
    }
    plan = plan_duration(target_duration_sec=4.0, available_count=1, pace="balanced")
    music = [MusicTrack(music_id="bgm_1", title="Zen", category="japanese", filename="zen.mp3")]
    fake_edl = EditDecisionList(
        title="北海道回憶",
        subtitle="12/12",
        music_id="bgm_1",
        target_duration_sec=4.0,
        clips=[EDLClip(media_id="m1", duration_sec=4.0)],
    )

    prompts_seen = []

    def fake_generate_content(model, contents, config):
        prompts_seen.append(contents[0])
        resp = MagicMock()
        resp.parsed = fake_edl
        return resp

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = fake_generate_content

    with patch("google.genai.Client", return_value=mock_client):
        director = GeminiDirector(api_key="dummy-key", model_name="gemini-4-hydrogen")
        director.direct(
            items,
            feats,
            music,
            plan,
            "Trip",
            "Sapporo",
            scenic_ratio=0.70,
            scenic_ratio_is_recommendation=True,
        )
        director.direct(
            items,
            feats,
            music,
            plan,
            "Trip",
            "Sapporo",
            scenic_ratio=0.70,
            scenic_ratio_is_recommendation=False,
        )

    assert "AI 選片比例建議（軟參考）" in prompts_seen[0]
    assert '"photo_category": "people"' in prompts_seen[0]
    assert '"decision_score": 84.5' in prompts_seen[0]
    assert "純風景照比例控制（重要）" in prompts_seen[1]


def test_decision_model_and_free_key_resolution(monkeypatch, tmp_path: Path):
    assert DECISION_MODEL == "gemini-decision-2"

    # Prefer GEMINI_API_KEY_FREE over GEMINI_API_KEY_DEV_FREE and GEMINI_API_KEY
    monkeypatch.setenv("GEMINI_API_KEY", "paid-key")
    monkeypatch.setenv("GEMINI_API_KEY_FREE", "free-key")
    monkeypatch.setenv("GEMINI_API_KEY_DEV_FREE", "dev-free-key")
    cfg = PipelineConfig(input_dir=tmp_path, output_dir=tmp_path)
    cfg.resolve_credentials()
    assert cfg.gemini_api_key == "paid-key"
    assert cfg.gemini_api_key_free == "free-key"

    # Fall back to GEMINI_API_KEY_DEV_FREE when GEMINI_API_KEY_FREE is absent
    monkeypatch.delenv("GEMINI_API_KEY_FREE", raising=False)
    cfg2 = PipelineConfig(input_dir=tmp_path, output_dir=tmp_path)
    cfg2.resolve_credentials()
    assert cfg2.gemini_api_key_free == "dev-free-key"

    # Pipeline passes gemini_api_key_free to DecisionCurator when instantiated
    input_dir = tmp_path / "in"
    output_dir = tmp_path / "out"
    input_dir.mkdir()
    _write_distinct_photo(input_dir / "one.jpg", seed=11)
    captured_keys = []

    class RecordingCurator(DecisionCurator):
        def __init__(self, api_key, **kwargs):
            captured_keys.append(api_key)
            super().__init__(
                api_key=api_key,
                request_fn=lambda payload: (
                    200,
                    {"answers": {"is_memorable_travel_photo": {"noul": 0.1}}},
                ),
                **kwargs,
            )

    cfg3 = PipelineConfig(
        input_dir=input_dir,
        output_dir=output_dir,
        target_duration_sec=None,
        min_assets_30s=1,
        vision_backend="local",
        director_backend="local",
        enable_decision_curation=True,
        gemini_api_key="paid-key",
        gemini_api_key_free="free-key",
    )
    with patch("auto_video_editor.pipeline.DecisionCurator", RecordingCurator):
        run_pipeline(cfg3)
    assert captured_keys == ["free-key"]
