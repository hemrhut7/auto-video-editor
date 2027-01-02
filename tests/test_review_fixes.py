from pathlib import Path

from auto_video_editor.duration import plan_duration
from auto_video_editor.models import EDLClip, EditDecisionList, MediaItem, MusicTrack, VisionFeatures
from auto_video_editor.pipeline import format_music_credit
from auto_video_editor.stages.audio import snap_durations_to_beats
from auto_video_editor.stages.director import _sanitize_edl, load_music_library


def test_snap_durations_never_produces_negative_duration_on_dense_clips():
    raw = [1.0] * 12
    beats = [0.5 * i for i in range(21)]
    snapped = snap_durations_to_beats(raw, beats, target_duration_sec=10.0, min_clip_sec=1.0)
    assert len(snapped) == 12
    assert all(d > 0.0 for d in snapped)
    assert abs(sum(snapped) - 10.0) < 0.05


def test_sanitize_edl_strips_anonymous_attribution_and_credits(tmp_path: Path):
    items = {
        "m1": MediaItem(
            media_id="m1",
            file_path=tmp_path / "m1.jpg",
            media_type="photo",
            width=1080,
            height=1920,
            uploader="SecretAlice",
            quote_text="偷偷說這家超好吃",
            is_anonymous_quote=True,
        ),
        "m2": MediaItem(
            media_id="m2",
            file_path=tmp_path / "m2.jpg",
            media_type="photo",
            width=1080,
            height=1920,
            uploader="Bob",
        ),
    }
    feats = {k: VisionFeatures(media_id=k) for k in items}
    plan = plan_duration(target_duration_sec=6.0, available_count=2, pace="balanced")
    edl = EditDecisionList(
        title="Test",
        music_id="none",
        target_duration_sec=6.0,
        clips=[
            EDLClip(media_id="m1", duration_sec=3.0, caption_text="「偷偷說這家超好吃」— SecretAlice"),
            EDLClip(media_id="m2", duration_sec=3.0),
        ],
        credits=["SecretAlice", "Bob", "無名"],
    )
    sanitized = _sanitize_edl(edl, items, feats, [], plan, enable_captions=True)
    assert "SecretAlice" not in (sanitized.clips[0].caption_text or "")
    assert sanitized.credits == []


def test_load_music_library_blocks_path_traversal(tmp_path: Path):
    secret = tmp_path / "outside.mp3"
    secret.write_bytes(b"fake")
    music_dir = tmp_path / "music"
    music_dir.mkdir()
    (music_dir / "music_library.json").write_text(
        '[{"music_id": "bad", "title": "Bad", "filename": "../outside.mp3"}]',
        encoding="utf-8",
    )
    assert load_music_library(music_dir) == []


def test_format_music_credit_includes_title_artist_and_license():
    track = MusicTrack(
        music_id="bgm_1",
        title="Bamboo Shadow Waltz",
        artist="Open Lo-Fi (CC0)",
        filename="japanese/bamboo-shadow-waltz.mp3",
        license_note="CC0 1.0 Universal",
    )
    credit = format_music_credit(track)
    assert "Bamboo Shadow Waltz" in credit
    assert "Open Lo-Fi (CC0)" in credit
    assert "CC0 1.0 Universal" in credit


def test_find_default_music_dir_falls_back_to_cwd_when_package_installed_elsewhere(
    tmp_path: Path, monkeypatch
):
    from auto_video_editor import config as cfg_mod

    fake_site_packages = tmp_path / "site-packages-root"
    fake_cwd = tmp_path / "app"
    cwd_music = fake_cwd / "assets" / "music"
    cwd_music.mkdir(parents=True)
    (cwd_music / "music_library.json").write_text("[]", encoding="utf-8")

    monkeypatch.delenv("MUSIC_DIR", raising=False)
    monkeypatch.setattr(cfg_mod, "DEFAULT_MODULE_ROOT", fake_site_packages)
    monkeypatch.chdir(fake_cwd)

    assert cfg_mod.find_default_music_dir() == cwd_music

    env_music = tmp_path / "custom-music"
    env_music.mkdir()
    (env_music / "music_library.json").write_text("[]", encoding="utf-8")
    monkeypatch.setenv("MUSIC_DIR", str(env_music))
    assert cfg_mod.find_default_music_dir() == env_music


def test_sanitize_edl_sanitizes_story_cards_anonymity_and_award_badges(tmp_path: Path):
    from datetime import datetime
    from auto_video_editor.models import MenuHighlightEntry, QuoteEntry, StoryCard

    p1 = tmp_path / "a.jpg"
    p2 = tmp_path / "b.jpg"
    menu_img = tmp_path / "menu.jpg"
    p1.write_bytes(b"x")
    p2.write_bytes(b"y")
    menu_img.write_bytes(b"z")

    items = {
        "m2": MediaItem(
            media_id="m2",
            file_path=p2,
            media_type="photo",
            width=100,
            height=100,
            captured_at=datetime(2026, 12, 12, 18, 0, 0),
            uploader="Bob",
        ),
        "m1": MediaItem(
            media_id="m1",
            file_path=p1,
            media_type="photo",
            width=100,
            height=100,
            captured_at=datetime(2026, 12, 12, 10, 0, 0),
            uploader="Alice",
            spot_name="白良濱海灘",
            quote_text="白良濱夕陽超美！",
            quote_speaker="Alice",
            award_title="白濱海鮮王",
            award_rank=1,
        ),
    }
    feats = {"m1": VisionFeatures(media_id="m1"), "m2": VisionFeatures(media_id="m2")}
    plan = plan_duration(target_duration_sec=8.0, available_count=2, pace="balanced")
    edl = EditDecisionList(
        title="雪國美食巡禮",
        subtitle="12/12",
        music_id="none",
        target_duration_sec=8.0,
        # Intentionally out of chronological order (m2 before m1) + dirty time-slot landmark
        clips=[
            EDLClip(media_id="m2", duration_sec=4.0, landmark_label="晚餐時段"),
            EDLClip(media_id="m1", duration_sec=4.0, landmark_label="午餐時段"),
        ],
        story_cards=[
            StoryCard(
                card_type="quote",
                after_clip_index=99,
                heading="SecretAlice",
                body="只有兩則時不應生成",
                duration_sec=5.0,
            ),
            StoryCard(
                card_type="menu",
                after_clip_index=1,
                heading="湯咖哩名店",
                body="招牌雞腿湯咖哩、炙燒起司飯",
                duration_sec=2.5,
                source_id="menu-1",
            ),
        ],
        credits=["Alice", "Bob"],
        updated_story_summary="- 12/12：札幌排隊吃湯咖哩。",
    )
    menus = [MenuHighlightEntry(id="menu-1", restaurantType="湯咖哩名店", mustTry=["招牌雞腿湯咖哩"], image_path=menu_img)]

    # Copy before first in-place sanitize
    edl2 = edl.model_copy(deep=True)

    # Both quote and menu standalone story cards are stripped; time-slot labels stripped/replaced by spot_name
    few_quotes = [QuoteEntry(id="q1", text="留言一"), QuoteEntry(id="q2", text="留言二")]
    sanitized = _sanitize_edl(edl, items, feats, [], plan, enable_captions=True, quotes=few_quotes, menus=menus)
    assert [c.media_id for c in sanitized.clips] == ["m1", "m2"]
    assert sanitized.clips[0].landmark_label == "白良濱海灘"
    assert sanitized.clips[1].landmark_label is None
    assert sanitized.clips[0].award_badge is None
    assert sanitized.clips[0].caption_text == "白良濱夕陽超美！"
    assert sanitized.credits == []
    assert sanitized.story_cards == []

    # Even with >= 3 text-only quotes -> story cards remain empty
    many_quotes = [
        QuoteEntry(id="q1", text="等兩小時半的湯咖哩到底多好吃"),
        QuoteEntry(id="q2", text="外面零下十度但冰還是要吃"),
        QuoteEntry(id="q3", text="到底在嗆什麼啦樓下輸贏"),
    ]
    sanitized2 = _sanitize_edl(edl2, items, feats, [], plan, enable_captions=True, quotes=many_quotes, menus=menus)
    assert sanitized2.story_cards == []


def test_renderer_renders_themed_cards_menu_bg_and_map_transition(tmp_path: Path, monkeypatch):
    from PIL import Image, ImageDraw
    from auto_video_editor.models import MapTransition, StoryCard
    from auto_video_editor.stages.renderer import render_highlight_video

    drawn_texts: list[str] = []
    orig_text = ImageDraw.ImageDraw.text

    def spy_text(self, xy, text, *args, **kwargs):
        drawn_texts.append(str(text))
        return orig_text(self, xy, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", spy_text)

    img_path = tmp_path / "photo.jpg"
    menu_bg = tmp_path / "menu.jpg"
    map_img = tmp_path / "handdrawn_map.webp"
    Image.new("RGB", (540, 960), (60, 110, 160)).save(img_path)
    Image.new("RGB", (540, 720), (140, 90, 60)).save(menu_bg)
    Image.new("RGB", (800, 800), (190, 210, 185)).save(map_img, format="WEBP")

    media = MediaItem(
        media_id="m1",
        file_path=img_path,
        media_type="photo",
        width=540,
        height=960,
        uploader="寶包",
        award_title="雪國構圖王",
    )
    edl = EditDecisionList(
        title="雪國遠征",
        subtitle="12/12",
        music_id="none",
        target_duration_sec=1.5,
        clips=[EDLClip(media_id="m1", duration_sec=1.5, award_badge="雪國構圖王")],
        story_cards=[
            StoryCard(
                card_type="quote",
                after_clip_index=1,
                heading="",
                items=["等兩小時半的湯咖哩", "零下十度照吃霜淇淋", "樓下輸贏啊"],
                duration_sec=2.0,
            ),
            StoryCard(
                card_type="menu",
                after_clip_index=1,
                heading="湯咖哩名店",
                body="招牌雞腿湯咖哩、炙燒起司飯",
                duration_sec=2.0,
                background_image_path=menu_bg,
            ),
        ],
        map_transitions=[
            MapTransition(
                after_clip_index=1,
                from_lat=44.02,
                from_lng=144.26,
                to_lat=43.76,
                to_lng=142.36,
                from_label="網走",
                to_label="旭川",
                distance_km=155.0,
                duration_sec=1.8,
                previous_segments=[[43.06, 141.35, 44.02, 144.26]],
            )
        ],
    )
    out_mp4 = tmp_path / "highlight.mp4"
    dur = render_highlight_video(
        edl=edl,
        media_map={"m1": media},
        features_map={"m1": VisionFeatures(media_id="m1")},
        audio_plan=None,
        output_path=out_mp4,
        target_w=360,
        target_h=640,
        fps=10,
        theme_primary_color="#2E2448",
        theme_bg_color="#F8F4EA",
        handdrawn_map_path=map_img,
        handdrawn_map_bounds={"west": 139.0, "east": 146.0, "south": 41.0, "north": 45.6},
        map_tile_source="offline",
    )
    assert out_mp4.is_file() and out_mp4.stat().st_size > 0
    # Quote & menu cards both skipped; renders photo (1.5s) + map transition (1.8s) = ~3.3s
    assert 2.8 <= dur < 4.5
    assert not any(
        "雪國構圖王" in t or "任務大賞" in t or "湯咖哩名店" in t or "招牌雞腿湯咖哩" in t
        for t in drawn_texts
    )


def test_build_map_transitions_cross_area_threshold_no_ping_pong_and_ratio_cap(tmp_path: Path, monkeypatch):
    from PIL import Image, ImageDraw
    from auto_video_editor.models import MapTransition
    from auto_video_editor.pipeline import _build_map_transitions
    from auto_video_editor.stages import renderer as renderer_mod

    pts = [
        ("關西機場", 34.434, 135.244),
        ("紀之川休息站", 34.260, 135.340),
        ("白良濱", 33.685, 135.344),
        ("白良濱商店街", 33.700, 135.370),  # ~2.9 km from 白良濱 (< 10 km -> must NOT emit transition)
        ("午餐時段", 33.485, 135.795),
        ("那智瀑布", 33.675, 135.887),
        ("白良濱", 33.685, 135.344),        # A -> B -> A revisit ping-pong -> must NOT emit transition
    ]
    media_map = {}
    clips = []
    for i, (lbl, lat, lng) in enumerate(pts):
        p = tmp_path / f"p{i}.jpg"
        Image.new("RGB", (100, 100)).save(p)
        mid = f"m{i}"
        media_map[mid] = MediaItem(
            media_id=mid, file_path=p, media_type="photo", width=100, height=100, lat=lat, lng=lng, spot_name=lbl
        )
        clips.append(EDLClip(media_id=mid, duration_sec=2.0, landmark_label=lbl))

    edl = EditDecisionList(title="測試", music_id="none", target_duration_sec=100.0, clips=clips)
    # Uncapped by duration ratio -> 4 distinct forward legs >= 10 km (short leg & revisit return leg excluded)
    transitions = _build_map_transitions(edl, media_map)
    assert len(transitions) == 4
    assert all(t.distance_km >= 10.0 for t in transitions)
    assert transitions[0].previous_segments == []
    assert len(transitions[1].previous_segments) == 1
    assert len(transitions[3].previous_segments) == 3
    assert transitions[2].to_label == ""  # "午餐時段" stripped

    # Ratio cap: 40s video * 15% = 6.0s -> with 2.2s per transition, at most 2 transitions (keeps longest distances)
    capped = _build_map_transitions(
        edl,
        media_map,
        min_distance_km=10.0,
        duration_sec=2.2,
        target_duration_sec=40.0,
        max_transition_ratio=0.15,
    )
    assert len(capped) == 2
    assert sum(t.duration_sec for t in capped) <= 40.0 * 0.15

    drawn_texts: list[str] = []
    orig_text = ImageDraw.ImageDraw.text

    def spy_text(self, xy, text, *args, **kwargs):
        drawn_texts.append(str(text))
        return orig_text(self, xy, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", spy_text)

    clip = renderer_mod._make_map_transition_clip(
        MapTransition(
            after_clip_index=1,
            from_lat=33.685,
            from_lng=135.344,
            to_lat=33.485,
            to_lng=135.795,
            from_label="午餐時段",
            to_label="旅途移動",
            distance_km=47.0,
            duration_sec=1.5,
            previous_segments=[[34.434, 135.244, 33.685, 135.344]],
        ),
        target_w=360,
        target_h=640,
        map_tile_source="offline",
    )
    frame_start = clip.get_frame(0.1)
    frame_end = clip.get_frame(1.4)
    assert frame_start.shape == (640, 360, 3)
    assert frame_end.shape == (640, 360, 3)
    assert not (frame_start == frame_end).all()
    assert drawn_texts and drawn_texts[-1] == "47 km"
    assert not any("旅途移動" in t or "時段" in t for t in drawn_texts)
    clip.close()


def test_map_transition_frames_active_segment_only_and_filters_origin_airport(tmp_path: Path, monkeypatch):
    from PIL import Image
    from auto_video_editor.models import MapTransition
    from auto_video_editor.pipeline import _build_map_transitions, _filter_destination_route_points
    from auto_video_editor.stages import renderer as renderer_mod

    # 1. _make_map_transition_clip must frame _render_map_canvas strictly on active (from, to) points
    captured_pts = []
    orig_render_canvas = renderer_mod._render_map_canvas

    def spy_canvas(points, *args, **kwargs):
        captured_pts.append(list(points))
        return orig_render_canvas(points, *args, **kwargs)

    monkeypatch.setattr(renderer_mod, "_render_map_canvas", spy_canvas)

    clip = renderer_mod._make_map_transition_clip(
        MapTransition(
            after_clip_index=1,
            from_lat=34.2142,
            from_lng=134.0156,
            to_lat=34.3299,
            to_lng=134.0439,
            from_label="高松機場",
            to_label="栗林公園",
            distance_km=13.1,
            duration_sec=1.5,
            previous_segments=[[24.2647, 120.6206, 34.2142, 134.0156]],  # 1,655 km RMQ -> TAK leg
        ),
        target_w=360,
        target_h=640,
        map_tile_source="offline",
    )
    clip.close()
    assert len(captured_pts) == 1
    assert captured_pts[0] == [(34.2142, 134.0156), (34.3299, 134.0439)]

    # 2. _build_map_transitions skips distant RMQ -> TAK jump while keeping local Kagawa transition & keeping clip
    pts = [
        ("臺中國際機場", 24.2647, 120.6206),
        ("高松機場", 34.2142, 134.0156),
        ("栗林公園", 34.3299, 134.0439),
        ("金刀比羅宮", 34.1840, 133.8094),
    ]
    media_map = {}
    clips = []
    for i, (lbl, lat, lng) in enumerate(pts):
        p = tmp_path / f"k{i}.jpg"
        Image.new("RGB", (100, 100)).save(p)
        mid = f"k{i}"
        media_map[mid] = MediaItem(
            media_id=mid, file_path=p, media_type="photo", width=100, height=100, lat=lat, lng=lng, spot_name=lbl
        )
        clips.append(EDLClip(media_id=mid, duration_sec=2.0, landmark_label=lbl))

    edl = EditDecisionList(title="高松測試", music_id="none", target_duration_sec=60.0, clips=clips)
    transitions = _build_map_transitions(edl, media_map)
    assert len(edl.clips) == 4  # airport clip remains in the video
    assert all(t.distance_km < 300.0 for t in transitions)
    assert all("臺中" not in t.from_label and "臺中" not in t.to_label for t in transitions)
    assert any(t.from_label == "高松機場" and t.to_label == "栗林公園" for t in transitions)

    # 3. _filter_destination_route_points removes RMQ from outro route while keeping all 3 Kagawa stops
    raw_route = [{"name": n, "lat": lat, "lng": lng} for n, lat, lng in pts] + [
        {"name": "臺中國際機場", "lat": 24.2647, "lng": 120.6206}
    ]
    filtered = _filter_destination_route_points(raw_route)
    assert [p["name"] for p in filtered] == ["高松機場", "栗林公園", "金刀比羅宮"]


def test_in_flight_photos_skip_map_transitions(tmp_path: Path):
    from PIL import Image
    from auto_video_editor.pipeline import _build_map_transitions

    pts = [
        ("高松機場", 34.3405, 134.2755),  # over Seto Inland Sea, labeled Airplane wing
        ("栗林公園", 34.3299, 134.0439),
        ("金刀比羅宮", 34.1840, 133.8094),
    ]
    media_map = {}
    features_map = {}
    clips = []
    for i, (lbl, lat, lng) in enumerate(pts):
        p = tmp_path / f"f{i}.jpg"
        Image.new("RGB", (100, 100)).save(p)
        mid = f"f{i}"
        media_map[mid] = MediaItem(
            media_id=mid, file_path=p, media_type="photo", width=100, height=100, lat=lat, lng=lng, spot_name=lbl
        )
        features_map[mid] = VisionFeatures(
            media_id=mid,
            labels=["Sky", "Airplane wing", "Cloudscape"] if i == 0 else ["Park", "Nature"],
        )
        clips.append(EDLClip(media_id=mid, duration_sec=2.0, landmark_label=lbl))

    edl = EditDecisionList(title="測試", music_id="none", target_duration_sec=60.0, clips=clips)
    transitions = _build_map_transitions(edl, media_map, features_map=features_map)
    assert len(edl.clips) == 3  # airplane photo remains in video
    assert len(transitions) == 1
    assert transitions[0].from_label == "栗林公園"
    assert transitions[0].to_label == "金刀比羅宮"


def test_map_transitions_skip_single_photo_locations(tmp_path: Path):
    from PIL import Image
    from auto_video_editor.pipeline import _build_map_transitions

    pts = [
        ("高松機場", 34.3405, 134.2755),    # lone first photo (no in-flight labels) -> count 1
        ("栗林公園", 34.3299, 134.0439),    # Takamatsu area (~2.5 km from 高松港) -> count 2
        ("高松港", 34.3527, 134.0481),      # Takamatsu area -> count 2
        ("金刀比羅宮", 34.1840, 133.8094),  # Kotohira area -> count 2
        ("金刀比羅宮", 34.1850, 133.8167),  # Kotohira area -> count 2
        ("雲邊寺", 34.0564, 133.7085),      # lone pass-by photo -> count 1
    ]
    media_map = {}
    clips = []
    for i, (lbl, lat, lng) in enumerate(pts):
        p = tmp_path / f"s{i}.jpg"
        Image.new("RGB", (100, 100)).save(p)
        mid = f"s{i}"
        media_map[mid] = MediaItem(
            media_id=mid, file_path=p, media_type="photo", width=100, height=100, lat=lat, lng=lng, spot_name=lbl
        )
        clips.append(EDLClip(media_id=mid, duration_sec=2.0, landmark_label=lbl))

    edl = EditDecisionList(title="單張排除測試", music_id="none", target_duration_sec=60.0, clips=clips)
    transitions = _build_map_transitions(edl, media_map, min_area_clips=2)
    assert len(edl.clips) == 6
    assert len(transitions) == 1
    assert transitions[0].after_clip_index == 3
    assert transitions[0].from_label == "高松港"
    assert transitions[0].to_label == "金刀比羅宮"


def test_map_transitions_bridge_gpsless_clips_and_default_threshold(tmp_path: Path):
    from PIL import Image
    from auto_video_editor.config import PipelineConfig
    from auto_video_editor.pipeline import _build_map_transitions

    cfg = PipelineConfig(input_dir=tmp_path, output_dir=tmp_path / "out")
    assert cfg.min_map_area_clips == 3

    pts = [
        ("栗林公園", 34.3299, 134.0439),    # Takamatsu area (3 clips)
        ("高松港", 34.3527, 134.0481),
        ("高松市區", 34.3466, 134.0476),
        ("", None, None),                    # GPS-less clip in between (e.g. menu/indoor)
        ("金刀比羅宮", 34.1840, 133.8094),  # Kotohira area (3 clips)
        ("金刀比羅宮", 34.1850, 133.8167),
        ("金刀比羅宮", 34.1860, 133.8120),
    ]
    media_map = {}
    clips = []
    for i, (lbl, lat, lng) in enumerate(pts):
        p = tmp_path / f"g{i}.jpg"
        Image.new("RGB", (100, 100)).save(p)
        mid = f"g{i}"
        media_map[mid] = MediaItem(
            media_id=mid, file_path=p, media_type="photo", width=100, height=100, lat=lat, lng=lng, spot_name=lbl or None
        )
        clips.append(EDLClip(media_id=mid, duration_sec=2.0, landmark_label=lbl or None))

    edl = EditDecisionList(title="無GPS銜接測試", music_id="none", target_duration_sec=60.0, clips=clips)
    transitions = _build_map_transitions(edl, media_map, min_area_clips=cfg.min_map_area_clips)
    assert len(transitions) == 1
    assert transitions[0].after_clip_index == 4
    assert transitions[0].from_label == "高松市區"
    assert transitions[0].to_label == "金刀比羅宮"


def test_map_transitions_connected_components_chain_island_zones(tmp_path: Path):
    from datetime import datetime
    from PIL import Image
    from auto_video_editor.pipeline import _build_map_transitions

    # Takamatsu (3 clips) -> Shodoshima chained across 2 towns (Angel Road <-> Olive Park 7.8km <-> Kankakei 5.1km;
    # Angel Road <-> Kankakei is 11.0km > 8km!) -> return to Takamatsu (> 45 min later).
    pts = [
        ("高松市", 34.3466, 134.0476, datetime(2026, 12, 16, 16, 0)),
        ("栗林公園", 34.3299, 134.0439, datetime(2026, 12, 16, 17, 0)),
        ("高松港", 34.3527, 134.0481, datetime(2026, 12, 17, 8, 30)),
        ("土莊町", 34.4776, 134.1886, datetime(2026, 12, 17, 10, 30)),    # Angel Road
        ("小豆島町", 34.4729, 134.2737, datetime(2026, 12, 17, 12, 30)),  # Olive Park (7.8km from Angel Road)
        ("小豆島町", 34.5137, 134.3005, datetime(2026, 12, 17, 15, 30)),  # Kankakei (5.1km from Olive Park, 11km from Angel Road)
        ("高松市", 34.3466, 134.0476, datetime(2026, 12, 17, 19, 30)),    # Return to Takamatsu (4h later)
    ]
    media_map = {}
    clips = []
    for i, (lbl, lat, lng, dt) in enumerate(pts):
        p = tmp_path / f"cc{i}.jpg"
        Image.new("RGB", (100, 100)).save(p)
        mid = f"cc{i}"
        media_map[mid] = MediaItem(
            media_id=mid, file_path=p, media_type="photo", width=100, height=100,
            lat=lat, lng=lng, spot_name=lbl, captured_at=dt,
        )
        clips.append(EDLClip(media_id=mid, duration_sec=2.0, landmark_label=lbl))

    edl = EditDecisionList(title="連通區測試", music_id="none", target_duration_sec=90.0, clips=clips)
    transitions = _build_map_transitions(edl, media_map, min_area_clips=3)
    assert len(transitions) == 2
    assert (transitions[0].from_label, transitions[0].to_label, transitions[0].after_clip_index) == ("高松港", "土莊町", 3)
    assert (transitions[1].from_label, transitions[1].to_label, transitions[1].after_clip_index) == ("小豆島町", "高松市", 6)


def test_landmark_badges_merge_consecutive_identical_labels_and_split_on_interlude(tmp_path: Path, monkeypatch):
    from PIL import Image
    from auto_video_editor.models import MapTransition
    from auto_video_editor.stages import renderer as renderer_mod

    p = tmp_path / "img.jpg"
    Image.new("RGB", (360, 640), (120, 140, 160)).save(p)
    media_map = {}
    clips = []
    specs = [
        ("c1", "栗林公園", 2.0),
        ("c2", "栗林公園", 2.5),  # should merge with c1 -> [0.0, 4.5]
        ("c3", "四國村", 2.0),    # new label -> [4.5, 6.5]
        ("c4", "四國村", 2.0),    # after map transition -> MUST split!
    ]
    for mid, lbl, dur in specs:
        media_map[mid] = MediaItem(media_id=mid, file_path=p, media_type="photo", width=360, height=640)
        clips.append(EDLClip(media_id=mid, duration_sec=dur, landmark_label=lbl))

    edl = EditDecisionList(
        title="合併測試",
        music_id="none",
        target_duration_sec=10.0,
        clips=clips,
        map_transitions=[
            MapTransition(
                after_clip_index=3,
                from_lat=34.33,
                from_lng=134.04,
                to_lat=34.345,
                to_lng=134.11,
                from_label="栗林公園",
                to_label="四國村",
                distance_km=12.0,
                duration_sec=1.5,
            )
        ],
    )

    emitted: list[tuple[str, float, float]] = []
    orig_badge = renderer_mod._make_landmark_badge

    def spy_badge(label, *args, duration, start_time, **kwargs):
        emitted.append((label, round(start_time, 2), round(duration, 2)))
        return orig_badge(label, *args, duration=duration, start_time=start_time, **kwargs)

    monkeypatch.setattr(renderer_mod, "_make_landmark_badge", spy_badge)
    out_mp4 = tmp_path / "merged.mp4"
    renderer_mod.render_highlight_video(
        edl=edl,
        media_map=media_map,
        features_map={},
        audio_plan=None,
        output_path=out_mp4,
        target_w=180,
        target_h=320,
        fps=5,
        outro_wall_duration_sec=0.0,
        map_tile_source="offline",
    )
    assert emitted == [
        ("栗林公園", 0.0, 4.5),
        ("四國村", 4.5, 2.0),
        ("四國村", 8.0, 2.0),
    ]


def test_journey_map_recap_no_text_labels_bottom_short_bgm_and_polaroids(tmp_path: Path, monkeypatch):
    import numpy as np
    from PIL import Image, ImageDraw
    from auto_video_editor.stages import renderer as renderer_mod

    assert renderer_mod._shorten_music_credit(
        "Music: Wanderlust — Declan DP (Creative Commons / Royalty-free (Declan DP))"
    ) == "Music: Wanderlust · Declan DP"

    # 28 geographically realistic Kagawa points including multi-photo clusters
    coords = [
        ("栗林公園南湖", 34.3273, 134.0425),
        ("栗林公園北湖", 34.3300, 134.0449),
        ("栗林公園掬月亭", 34.3280, 134.0423),
        ("高松港旅客大樓", 34.3576, 134.0522),
        ("高松城", 34.3504, 134.0518),
        ("高松中央公園", 34.3401, 134.0468),
        ("丸龜町商店街", 34.3460, 134.0507),
        ("丸龜町GREEN", 34.3421, 134.0496),
        ("高松車站廣場", 34.3508, 134.0465),
        ("天使之路入口", 34.4780, 134.1887),
        ("天使之路沙洲", 34.4770, 134.1872),
        ("小豆島土庄港", 34.4875, 134.1755),
        ("橄欖公園風車", 34.4713, 134.2707),
        ("橄欖公園海濱", 34.4685, 134.2740),
        ("呆呆獸公園", 34.2471, 133.9328),
        ("雲邊寺山頂公園", 34.0353, 133.7218),
        ("天空之鞦韆", 34.0367, 133.7230),
        ("雲邊寺纜車", 34.0564, 133.7085),
        ("金刀比羅宮表參道", 34.1875, 133.8191),
        ("金刀比羅宮御本宮", 34.1840, 133.8113),
        ("金刀比羅宮大門", 34.1850, 133.8167),
        ("滿濃公園東口", 34.1647, 133.8878),
        ("滿濃公園點燈", 34.1635, 133.8875),
        ("四國村入口", 34.3442, 134.1084),
        ("四國村美術館", 34.3459, 134.1099),
        ("屋島寺", 34.3573, 134.1019),
        ("獅子之靈巖展望台", 34.3581, 134.0986),
        ("丸龜城", 34.2861, 133.8003),
    ]
    route_points = []
    for i, (name, lat, lng) in enumerate(coords):
        p = tmp_path / f"pt{i}.jpg"
        Image.new("RGB", (240, 240), ((20 * i) % 255, 120, 220 - ((12 * i) % 180))).save(p)
        route_points.append({"name": name, "lat": lat, "lng": lng, "photo_path": str(p)})

    drawn_texts: list[tuple[str, float]] = []
    drawn_lines: list = []
    pasted_cards: list[tuple[int, int]] = []
    orig_text = ImageDraw.ImageDraw.text
    orig_line = ImageDraw.ImageDraw.line
    orig_paste = Image.Image.paste

    def spy_text(self, xy, text, *args, **kwargs):
        drawn_texts.append((str(text), float(xy[1])))
        return orig_text(self, xy, text, *args, **kwargs)

    def spy_line(self, xy, *args, **kwargs):
        drawn_lines.append(xy)
        return orig_line(self, xy, *args, **kwargs)

    def spy_paste(self, im, box=None, mask=None):
        if mask is not None and isinstance(im, Image.Image) and im.mode == "RGBA" and im.width >= 80:
            pasted_cards.append(im.size)
        return orig_paste(self, im, box, mask)

    def fake_render_map_canvas(pts, canvas_w, canvas_h, palette, **_kwargs):
        lats = [p[0] for p in pts]
        lngs = [p[1] for p in pts]
        min_lat, max_lat = min(lats), max(lats)
        min_lng, max_lng = min(lngs), max(lngs)
        lat_span = max(max_lat - min_lat, 0.05)
        lng_span = max(max_lng - min_lng, 0.05)

        def _proj(lat: float, lng: float) -> tuple[float, float]:
            x = (0.14 + 0.72 * ((lng - min_lng) / lng_span)) * canvas_w
            y = (0.19 + 0.62 * ((max_lat - lat) / lat_span)) * canvas_h
            return (x, y)

        return Image.new("RGB", (canvas_w, canvas_h), (225, 228, 222)), _proj

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", spy_text)
    monkeypatch.setattr(ImageDraw.ImageDraw, "line", spy_line)
    monkeypatch.setattr(Image.Image, "paste", spy_paste)
    monkeypatch.setattr(renderer_mod, "_render_map_canvas", fake_render_map_canvas)

    center = np.zeros((1920, 1080, 3), dtype=np.uint8)
    clip = renderer_mod._make_journey_map_recap_outro_clip(
        center_frame_rgb=center,
        route_points=route_points,
        music_credit="Music: Wanderlust — Declan DP (Creative Commons / Royalty-free (Declan DP))",
        target_w=1080,
        target_h=1920,
        duration=6.5,
    )
    frame_end = clip.get_frame(6.0)
    clip.close()
    assert frame_end.shape == (1920, 1080, 3)
    # Zero route lines and zero leader lines drawn
    assert drawn_lines == []
    # At least 25 polaroid cards placed and pasted on the final frame
    assert len(pasted_cards) >= 25
    # No stop location labels drawn at all; only shortened single-line BGM credit at bottom safe area
    assert all(pt["name"] not in txt for pt in route_points for txt, _ in drawn_texts)
    assert any(txt == "Music: Wanderlust · Declan DP" and y > 1920 * 0.78 for txt, y in drawn_texts)


def test_select_outro_map_photo_pins_prefers_curated_excludes_inflight_and_sorts_chronologically(tmp_path: Path):
    from datetime import datetime
    from PIL import Image
    from auto_video_editor.pipeline import _select_outro_map_photo_pins

    def _mk(mid: str, lat: float, lng: float, hour: int, minute: int, spot: str) -> MediaItem:
        p = tmp_path / f"{mid}.jpg"
        Image.new("RGB", (120, 120), (100, 140, 180)).save(p)
        return MediaItem(
            media_id=mid,
            file_path=p,
            media_type="photo",
            width=120,
            height=120,
            lat=lat,
            lng=lng,
            spot_name=spot,
            captured_at=datetime(2026, 12, 18, hour, minute, 0),
        )

    candidates = [
        _mk("inflight", 34.3405, 134.2755, 8, 0, "機窗"),
        _mk("origin_airport", 24.2647, 120.6206, 7, 0, "台中機場"),
        _mk("later_high", 34.1840, 133.8094, 15, 0, "金刀比羅宮"),
        _mk("early_low", 34.3299, 134.0439, 9, 30, "栗林公園"),
        _mk("mid_award", 34.4776, 134.1886, 12, 15, "天使之路"),
        _mk("burst_dup_low", 34.3299, 134.0439, 9, 31, "栗林公園"),
    ]
    candidates[4].award_rank = 1

    features_map = {
        "inflight": VisionFeatures(media_id="inflight", labels=["Sky", "Airplane wing", "Cloudscape"], decision_score=0.99),
        "origin_airport": VisionFeatures(media_id="origin_airport", labels=["Airport"], decision_score=0.95),
        "later_high": VisionFeatures(media_id="later_high", labels=["Shrine"], decision_score=0.92),
        "early_low": VisionFeatures(media_id="early_low", labels=["Park"], decision_score=0.60),
        "mid_award": VisionFeatures(media_id="mid_award", labels=["Beach"], decision_score=0.75),
        "burst_dup_low": VisionFeatures(media_id="burst_dup_low", labels=["Park"], decision_score=0.40),
    }

    pins = _select_outro_map_photo_pins(
        candidates,
        features_map,
        selected_ids={"later_high"},
        max_pins=3,
    )
    names = [p["name"] for p in pins]
    assert "機窗" not in names
    assert "台中機場" not in names
    # Chronological order of the 3 distinct curated destination photos
    assert names == ["栗林公園", "天使之路", "金刀比羅宮"]


def test_defaults_energetic_pace_and_daily_blocks_journey_map_recap(tmp_path: Path):
    from auto_video_editor.config import PACE_MAP_TRANSITION_SECONDS, PipelineConfig
    from auto_video_editor.stages.renderer import select_outro_style

    cfg = PipelineConfig(input_dir=tmp_path, output_dir=tmp_path)
    assert cfg.pace == "energetic"
    assert PACE_MAP_TRANSITION_SECONDS["energetic"] == 1.6
    assert PACE_MAP_TRANSITION_SECONDS["energetic"] < PACE_MAP_TRANSITION_SECONDS["balanced"]

    assert (
        select_outro_style(
            requested_style="journey_map_recap",
            has_map_route=True,
            allow_journey_map=False,
        )
        == "photo_wall_zoom_out"
    )
    used: list[str] = []
    for _ in range(6):
        picked = select_outro_style(
            used_styles=used,
            has_map_route=True,
            allow_journey_map=False,
        )
        assert picked != "journey_map_recap"
        used.append(picked)

    assert (
        select_outro_style(
            requested_style="journey_map_recap",
            has_map_route=True,
            allow_journey_map=True,
        )
        == "journey_map_recap"
    )
