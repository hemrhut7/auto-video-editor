from PIL import Image


def test_parse_ffprobe_display_dimensions_handles_rotation_and_sar():
    from auto_video_editor.stages.renderer import _parse_ffprobe_display_dimensions

    # iPhone / Android vertical video encoded 1920x1080 with -90 display matrix rotation
    dims_side_data = _parse_ffprobe_display_dimensions(
        {
            "streams": [
                {
                    "width": 1920,
                    "height": 1080,
                    "sample_aspect_ratio": "1:1",
                    "side_data_list": [{"rotation": -90}],
                }
            ]
        }
    )
    assert dims_side_data == (1080, 1920)

    # Android MP4 with stream tag rotate=270
    dims_tag = _parse_ffprobe_display_dimensions(
        {
            "streams": [
                {
                    "width": 1920,
                    "height": 1080,
                    "tags": {"rotate": "270"},
                }
            ]
        }
    )
    assert dims_tag == (1080, 1920)

    # Normal landscape video (rotation 0)
    dims_landscape = _parse_ffprobe_display_dimensions(
        {"streams": [{"width": 1920, "height": 1080, "sample_aspect_ratio": "1:1"}]}
    )
    assert dims_landscape == (1920, 1080)

    # Anamorphic 1440x1080 with SAR 4:3 -> 1920x1080
    dims_sar = _parse_ffprobe_display_dimensions(
        {"streams": [{"width": 1440, "height": 1080, "sample_aspect_ratio": "4:3"}]}
    )
    assert dims_sar == (1920, 1080)


def test_build_ffmpeg_video_filter_preserves_aspect_ratio():
    from auto_video_editor.stages.renderer import _build_ffmpeg_video_filter

    vf_portrait = _build_ffmpeg_video_filter(is_landscape=False, target_w=1080, target_h=1920)
    assert "force_original_aspect_ratio=increase" in vf_portrait
    assert "crop=1080:1920" in vf_portrait
    assert "setsar=1" in vf_portrait

    vf_landscape = _build_ffmpeg_video_filter(is_landscape=True, target_w=1080, target_h=1920)
    assert "force_original_aspect_ratio=decrease" in vf_landscape
    assert "overlay=(1080-w)/2:(1920-h)/2" in vf_landscape
    assert "setsar=1" in vf_landscape


def test_frame_video_pil_preserving_aspect_never_stretches():
    from auto_video_editor.stages.renderer import _frame_video_pil_preserving_aspect

    # Landscape 640x360 with bright red center bar -> must keep 16:9 inside 540x960 (bar height = 303px, NOT 960px)
    src_land = Image.new("RGB", (640, 360), (240, 20, 20))
    out_land = _frame_video_pil_preserving_aspect(src_land, target_w=540, target_h=960)
    assert out_land.size == (540, 960)
    # Top edge should be dark blurred/matte backdrop, NOT bright red (proves not stretched vertically)
    r_top, _, _ = out_land.getpixel((270, 20))
    r_mid, _, _ = out_land.getpixel((270, 480))
    assert r_top < 150, f"top border should be darkened backdrop, got R={r_top}"
    assert r_mid > 220, f"center should preserve foreground red, got R={r_mid}"

    # Portrait 360x640 -> fills 540x960 cleanly
    src_port = Image.new("RGB", (360, 640), (20, 220, 40))
    out_port = _frame_video_pil_preserving_aspect(src_port, target_w=540, target_h=960)
    assert out_port.size == (540, 960)
    _, g_top, _ = out_port.getpixel((270, 20))
    assert g_top > 200
