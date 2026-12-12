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
    assert "SecretAlice" not in sanitized.credits
    assert "無名" not in sanitized.credits
    assert sanitized.credits == ["Bob"]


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
