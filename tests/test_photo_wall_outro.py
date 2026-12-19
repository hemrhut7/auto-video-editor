from pathlib import Path

from PIL import Image

from auto_video_editor.models import MediaItem


def _make_solid_jpg(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (240, 320)) -> Path:
    img = Image.new("RGB", size, color)
    img.save(path, format="JPEG", quality=88)
    return path


def test_select_outro_wall_items_prioritizes_unselected_and_excludes_junk(tmp_path: Path):
    from auto_video_editor.pipeline import _select_outro_wall_items

    def _item(mid: str, color: tuple[int, int, int]) -> MediaItem:
        p = _make_solid_jpg(tmp_path / f"{mid}.jpg", color)
        return MediaItem(
            media_id=mid,
            file_path=p,
            thumbnail_path=p,
            media_type="photo",
            width=240,
            height=320,
        )

    m_sel_1 = _item("m_sel_1", (200, 40, 40))
    m_sel_last = _item("m_sel_last", (40, 200, 40))
    m_unsel_1 = _item("m_unsel_1", (40, 40, 200))
    m_unsel_2 = _item("m_unsel_2", (200, 200, 40))
    m_junk = _item("m_junk", (80, 80, 80))

    wall = _select_outro_wall_items(
        deduped=[m_sel_1, m_sel_last, m_unsel_1, m_unsel_2, m_junk],
        junk_items=[m_junk],
        selected_ids={"m_sel_1", "m_sel_last"},
        last_media_id="m_sel_last",
    )
    ids = [m.media_id for m in wall]
    assert "m_junk" not in ids, "junk photos must be excluded from photo wall"
    assert "m_sel_last" not in ids, "last clip sits in center tile, should not duplicate immediately"
    assert ids[:2] == ["m_unsel_1", "m_unsel_2"], "unselected photos must appear first around center"
    assert "m_sel_1" in ids


def test_build_photo_wall_canvas_places_center_and_fills_outer_tiles(tmp_path: Path):
    from auto_video_editor.stages.renderer import (
        _build_photo_wall_canvas,
        _compute_photo_wall_state,
    )

    center_img = Image.new("RGB", (180, 320), (250, 10, 10))
    outer_paths = [
        _make_solid_jpg(tmp_path / "u1.jpg", (10, 240, 10)),
        _make_solid_jpg(tmp_path / "u2.jpg", (10, 10, 240)),
        _make_solid_jpg(tmp_path / "u3.jpg", (240, 240, 10)),
    ]

    canvas, center_box = _build_photo_wall_canvas(
        center_image=center_img,
        wall_image_paths=outer_paths,
        tile_w=90,
        tile_h=160,
        cols=5,
        rows=5,
        gap_px=4,
    )
    assert canvas.size == (5 * 90 + 4 * 4, 5 * 160 + 4 * 4)
    cx0, cy0, cx1, cy1 = center_box
    assert (cx1 - cx0, cy1 - cy0) == (90, 160)
    # Center pixel should preserve center_img red color
    r, g, b = canvas.getpixel(((cx0 + cx1) // 2, (cy0 + cy1) // 2))
    assert r > 220 and g < 30 and b < 30

    # At t=0.0, viewport equals center_box with no dimming and bgm_alpha=0
    st0 = _compute_photo_wall_state(0.0, 4.0, canvas.width, canvas.height, center_box)
    assert st0["box"] == (float(cx0), float(cy0), float(cx1), float(cy1))
    assert st0["darken"] == 1.0
    assert st0["bgm_alpha"] == 0.0

    # At t=2.4 (after 2.2s zoom), viewport covers >=90% of full photo wall
    st_mid = _compute_photo_wall_state(2.4, 4.0, canvas.width, canvas.height, center_box)
    mw = st_mid["box"][2] - st_mid["box"][0]
    assert mw >= canvas.width * 0.90

    # At t=3.6 (final 1.8s window), dimmed gently & bgm_alpha > 0.8
    st_end = _compute_photo_wall_state(3.6, 4.0, canvas.width, canvas.height, center_box)
    assert 0.50 <= st_end["darken"] <= 0.72
    assert st_end["bgm_alpha"] >= 0.8
