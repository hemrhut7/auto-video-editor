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
        # Intentionally out of chronological order (m2 before m1)
        clips=[EDLClip(media_id="m2", duration_sec=4.0), EDLClip(media_id="m1", duration_sec=4.0)],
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

    # With < 3 text-only quotes -> quote card dropped, menu card keeps photo bg, clips sorted chronologically, zero credits
    few_quotes = [QuoteEntry(id="q1", text="留言一"), QuoteEntry(id="q2", text="留言二")]
    sanitized = _sanitize_edl(edl, items, feats, [], plan, enable_captions=True, quotes=few_quotes, menus=menus)
    assert [c.media_id for c in sanitized.clips] == ["m1", "m2"]
    assert sanitized.clips[0].award_badge == "白濱海鮮王"
    assert sanitized.clips[0].caption_text == "白良濱夕陽超美！"
    assert sanitized.credits == []
    assert len(sanitized.story_cards) == 1
    assert sanitized.story_cards[0].card_type == "menu"
    assert sanitized.story_cards[0].background_image_path == menu_img

    # With >= 3 text-only quotes -> combined multi-quote card kept with empty heading (no speaker names)
    many_quotes = [
        QuoteEntry(id="q1", text="等兩小時半的湯咖哩到底多好吃"),
        QuoteEntry(id="q2", text="外面零下十度但冰還是要吃"),
        QuoteEntry(id="q3", text="到底在嗆什麼啦樓下輸贏"),
    ]
    sanitized2 = _sanitize_edl(edl2, items, feats, [], plan, enable_captions=True, quotes=many_quotes, menus=menus)
    quote_cards = [c for c in sanitized2.story_cards if c.card_type == "quote"]
    assert len(quote_cards) == 1
    assert quote_cards[0].heading == ""
    assert len(quote_cards[0].items) == 3


def test_renderer_renders_themed_cards_menu_bg_and_map_transition(tmp_path: Path):
    from PIL import Image
    from auto_video_editor.models import MapTransition, StoryCard
    from auto_video_editor.stages.renderer import render_highlight_video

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
    )
    assert out_mp4.is_file() and out_mp4.stat().st_size > 0
    assert dur >= 7.0
