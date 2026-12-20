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


def test_select_outro_style_rotates_without_repeats_and_respects_override():
    from auto_video_editor.stages.renderer import OUTRO_STYLES, select_outro_style

    assert len(OUTRO_STYLES) == 4
    assert set(OUTRO_STYLES) == {
        "photo_wall_zoom_out",
        "filmstrip_roll",
        "journey_map_recap",
        "memory_rewind_flash",
    }

    # Explicit override respected
    assert select_outro_style(requested_style="filmstrip_roll", used_styles=["filmstrip_roll"], has_map_route=True) == "filmstrip_roll"
    # Map override falls back cleanly when no map route points available
    assert select_outro_style(requested_style="journey_map_recap", used_styles=[], has_map_route=False) == "photo_wall_zoom_out"

    # Full 4-episode rotation uses all 4 styles without repeating
    used = []
    for _ in range(4):
        picked = select_outro_style(used_styles=used, has_map_route=True)
        assert picked not in used
        used.append(picked)
    assert set(used) == set(OUTRO_STYLES)

    # 5th episode starts a new cycle and does NOT repeat the 4th episode's style
    fifth = select_outro_style(used_styles=used, has_map_route=True)
    assert fifth in OUTRO_STYLES and fifth != used[-1]

    # Without map route points, skips journey_map_recap and rotates among the other 3
    used_nomap = []
    for _ in range(3):
        picked = select_outro_style(used_styles=used_nomap, has_map_route=False)
        assert picked != "journey_map_recap"
        assert picked not in used_nomap
        used_nomap.append(picked)


def test_build_filmstrip_canvas_and_extract_route_points(tmp_path: Path):
    from auto_video_editor.stages.renderer import _build_filmstrip_canvas
    from auto_video_editor.stages.firebase_source import extract_route_points_for_dates

    center = Image.new("RGB", (180, 320), (220, 40, 40))
    others = [
        _make_solid_jpg(tmp_path / "f1.jpg", (40, 220, 40)),
        _make_solid_jpg(tmp_path / "f2.jpg", (40, 40, 220)),
        _make_solid_jpg(tmp_path / "f3.jpg", (220, 220, 40)),
    ]
    strip, frame0_box = _build_filmstrip_canvas(center, others, frame_w=180, frame_h=320, max_frames=5)
    assert strip.width > 180 * 4
    assert strip.height > 320  # includes top & bottom film sprocket bars
    x0, y0, x1, y1 = frame0_box
    assert (x1 - x0, y1 - y0) == (180, 320)

    daily_itinerary = {
        "2026-12-17": {
            "routePoints": [
                {"name": "高松港", "lat": 34.3527, "lng": 134.0481},
                {"name": "天使之路", "lat": 34.4776, "lng": 134.1886},
            ]
        },
        "2026-12-18": {
            "routePoints": [
                {"name": "金刀比羅宮", "lat": 34.1840, "lng": 133.8094},
            ]
        },
    }
    pts = extract_route_points_for_dates(daily_itinerary, ["2026-12-17", "2026-12-18"])
    assert len(pts) == 3
    assert [p["name"] for p in pts] == ["高松港", "天使之路", "金刀比羅宮"]
