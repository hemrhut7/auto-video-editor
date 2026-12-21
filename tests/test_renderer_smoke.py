from pathlib import Path

import numpy as np
import soundfile as sf
from moviepy import VideoFileClip
from PIL import Image, ImageDraw
from PIL.TiffImagePlugin import IFDRational

from auto_video_editor.config import PipelineConfig
from auto_video_editor.pipeline import run_pipeline


def _make_sample_photo(
    path: Path,
    width: int,
    height: int,
    color: tuple[int, int, int],
    lat_dms: tuple | None = None,
    lng_dms: tuple | None = None,
) -> None:
    img = Image.new("RGB", (width, height), color)
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 40, width - 40, height - 40], outline=(255, 255, 255), width=6)
    draw.ellipse([width // 3, height // 3, 2 * width // 3, 2 * height // 3], fill=(240, 200, 80))
    if lat_dms and lng_dms:
        exif = img.getexif()
        exif[0x8825] = {1: "N", 2: lat_dms, 3: "E", 4: lng_dms}
        img.save(path, format="JPEG", quality=90, exif=exif)
    else:
        img.save(path, format="JPEG", quality=90)


def test_offline_pipeline_renders_vertical_mp4(tmp_path: Path):
    input_dir = tmp_path / "photos"
    output_dir = tmp_path / "output"
    music_dir = tmp_path / "music"
    work_tmp = tmp_path / "tmp"
    input_dir.mkdir()
    music_dir.mkdir()

    _make_sample_photo(
        input_dir / "p1_portrait.jpg",
        720,
        1280,
        (40, 90, 150),
        lat_dms=(IFDRational(33, 1), IFDRational(40, 1), IFDRational(5736, 100)),
        lng_dms=(IFDRational(135, 1), IFDRational(20, 1), IFDRational(3660, 100)),
    )
    _make_sample_photo(input_dir / "p2_landscape.jpg", 1280, 720, (150, 70, 50))
    _make_sample_photo(input_dir / "p3_square.jpg", 900, 900, (50, 130, 80))

    (input_dir / "spots.json").write_text(
        '[{"name": "白良濱白色沙灘", "lat": 33.6826, "lng": 135.3435, "category": "景點"}]',
        encoding="utf-8",
    )
    (input_dir / "quotes.json").write_text(
        '[{"id": "q1", "text": "白良濱夕陽超美！", "speaker": "牡蠣", "isAnonymous": false, "media_files": ["p1_portrait.jpg"]}]',
        encoding="utf-8",
    )

    sr = 22050
    t = np.linspace(0, 8, sr * 8, endpoint=False)
    tone = (0.3 * np.sin(2 * np.pi * 330 * t)).astype(np.float32)
    sf.write(str(music_dir / "test_track.wav"), tone, sr)
    (music_dir / "music_library.json").write_text(
        '[{"music_id": "t1", "title": "Test Track", "filename": "test_track.wav", "mood_tags": ["upbeat"]}]',
        encoding="utf-8",
    )

    config = PipelineConfig(
        input_dir=input_dir,
        output_dir=output_dir,
        target_duration_sec=6.0,
        pace="balanced",
        title="Smoke Test",
        subtitle="Wakayama",
        vision_backend="local",
        director_backend="local",
        music_dir=music_dir,
        workspace_tmp_dir=work_tmp,
        width=540,
        height=960,
        fps=15,
    )
    report = run_pipeline(config)

    assert report.output_video_path.exists()
    assert report.edl_path.exists()
    assert report.geo_clusters_count >= 1
    assert report.quotes_matched_count == 1
    assert "白良濱白色沙灘" in report.featured_landmarks
    assert abs(report.actual_duration_sec - 6.0) <= 0.5

    clip = VideoFileClip(str(report.output_video_path))
    try:
        assert (clip.w, clip.h) == (540, 960)
        assert abs(clip.duration - 6.0) <= 0.5
    finally:
        clip.close()


def test_resolve_encode_settings_defaults_and_env_overrides(monkeypatch):
    from auto_video_editor.stages.renderer import _resolve_encode_settings

    monkeypatch.delenv("VIDEO_ENCODE_PRESET", raising=False)
    monkeypatch.delenv("VIDEO_ENCODE_THREADS", raising=False)
    monkeypatch.setattr("os.cpu_count", lambda: 8)
    cfg = _resolve_encode_settings()
    assert cfg["preset"] == "veryfast"
    assert cfg["threads"] == 8
    assert "-crf" in cfg["ffmpeg_params"] and "21" in cfg["ffmpeg_params"]
    assert "-movflags" in cfg["ffmpeg_params"] and "+faststart" in cfg["ffmpeg_params"]

    monkeypatch.setenv("VIDEO_ENCODE_PRESET", "faster")
    monkeypatch.setenv("VIDEO_ENCODE_THREADS", "4")
    cfg2 = _resolve_encode_settings()
    assert cfg2["preset"] == "faster"
    assert cfg2["threads"] == 4


def test_video_subclip_mutes_source_audio_and_never_ducks_bgm(tmp_path: Path, monkeypatch):
    import cv2
    from auto_video_editor.models import EDLClip, MediaItem
    from auto_video_editor.stages import renderer as renderer_mod

    vid_path = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (320, 240))
    for i in range(30):
        frame = np.full((240, 320, 3), (i * 5) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    item = MediaItem(
        media_id="v1",
        file_path=vid_path,
        media_type="video",
        width=320,
        height=240,
        duration_sec=2.0,
    )
    edl_clip = EDLClip(media_id="v1", media_type="video", start_sec=0.0, end_sec=1.5, duration_sec=1.5)
    cleanup: list = []
    try:
        clip, vid_audio = renderer_mod._build_video_subclip(item, edl_clip, 540, 960, cleanup)
        assert vid_audio is None
        assert clip.audio is None
    finally:
        for obj in reversed(cleanup):
            try:
                obj.close()
            except Exception:
                pass
