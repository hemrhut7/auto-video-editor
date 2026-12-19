from datetime import datetime, timezone
from pathlib import Path

from PIL import Image
from PIL.TiffImagePlugin import IFDRational

from auto_video_editor.duration import plan_duration
from auto_video_editor.models import MediaItem, QuoteEntry, SpotEntry, VisionFeatures
from auto_video_editor.stages.director import LocalHeuristicDirector
from auto_video_editor.stages.geo_context import (
    attach_quotes_to_media,
    cluster_media_by_location,
    haversine_meters,
    match_nearest_spot,
)
from auto_video_editor.stages.loader import _parse_exif_gps


def test_parse_exif_gps_with_dms_and_hemisphere(tmp_path: Path):
    img = Image.new("RGB", (100, 100), (10, 20, 30))
    exif = img.getexif()
    # 33 deg 40 min 57.36 sec N, 135 deg 20 min 36.60 sec E (Shirahama)
    exif[0x8825] = {
        1: "N",
        2: (IFDRational(33, 1), IFDRational(40, 1), IFDRational(5736, 100)),
        3: "E",
        4: (IFDRational(135, 1), IFDRational(20, 1), IFDRational(3660, 100)),
    }
    p = tmp_path / "gps.jpg"
    img.save(p, exif=exif)

    with Image.open(p) as loaded:
        coords = _parse_exif_gps(loaded)
    assert coords is not None
    lat, lng = coords
    assert abs(lat - 33.6826) < 0.001
    assert abs(lng - 135.3435) < 0.001


def test_parse_exif_gps_south_west_negative(tmp_path: Path):
    img = Image.new("RGB", (80, 80), (10, 20, 30))
    exif = img.getexif()
    exif[0x8825] = {
        1: "S",
        2: (33.0, 30.0, 0.0),
        3: "W",
        4: (70.0, 30.0, 0.0),
    }
    p = tmp_path / "sw.jpg"
    img.save(p, exif=exif)
    with Image.open(p) as loaded:
        coords = _parse_exif_gps(loaded)
    assert coords == (-33.5, -70.5)


def test_haversine_and_spot_matching():
    spots = [
        SpotEntry(name="白良濱白色沙灘", lat=33.6826, lng=135.3435, category="景點"),
        SpotEntry(name="Toretore 市場", lat=33.6810, lng=135.3748, category="美食"),
    ]
    assert haversine_meters(33.6826, 135.3435, 33.6830, 135.3440) < 100
    assert match_nearest_spot(33.6830, 135.3440, spots, radius_m=400.0) == "白良濱白色沙灘"
    assert match_nearest_spot(35.0116, 135.7681, spots, radius_m=400.0) is None


def test_spatial_clustering_and_quote_privacy(tmp_path: Path):
    t0 = datetime(2027, 5, 16, 9, 30, tzinfo=timezone.utc)
    t1 = datetime(2027, 5, 16, 9, 35, tzinfo=timezone.utc)
    t2 = datetime(2027, 5, 16, 12, 0, tzinfo=timezone.utc)

    items = [
        MediaItem(
            media_id="m_1",
            file_path=tmp_path / "shirahama_1.jpg",
            media_type="photo",
            width=1080,
            height=1920,
            captured_at=t0,
            lat=33.6826,
            lng=135.3435,
        ),
        MediaItem(
            media_id="m_2",
            file_path=tmp_path / "shirahama_2.jpg",
            media_type="photo",
            width=1080,
            height=1920,
            captured_at=t1,
            lat=33.6828,
            lng=135.3438,
        ),
        MediaItem(
            media_id="m_3",
            file_path=tmp_path / "toretore_1.jpg",
            media_type="photo",
            width=1920,
            height=1080,
            captured_at=t2,
            lat=33.6810,
            lng=135.3748,
        ),
    ]
    features = {m.media_id: VisionFeatures(media_id=m.media_id, overall_score=0.5) for m in items}
    spots = [
        SpotEntry(name="白良濱白色沙灘", lat=33.6826, lng=135.3435),
        SpotEntry(name="Toretore 市場", lat=33.6810, lng=135.3748),
    ]

    clusters = cluster_media_by_location(items, features, spots=spots, radius_m=400.0)
    assert len(clusters) == 2
    assert items[0].cluster_id == items[1].cluster_id
    assert items[2].cluster_id != items[0].cluster_id
    assert items[0].spot_name == "白良濱白色沙灘"
    assert items[2].spot_name == "Toretore 市場"

    quotes = [
        QuoteEntry(
            id="q1",
            text="沙灘踏浪超開心！",
            speaker="牡蠣",
            isAnonymous=False,
            media_files=["shirahama_1.jpg"],
        ),
        QuoteEntry(
            id="q2",
            text="偷偷說這家海鮮超猛",
            speaker="真實姓名不該出現",
            isAnonymous=True,
            lat=33.6811,
            lng=135.3749,
            createdAtMs=int(t2.timestamp() * 1000) + 10_000,
        ),
    ]

    matched = attach_quotes_to_media(items, features, quotes)
    assert matched == 2
    assert items[0].quote_text == "沙灘踏浪超開心！"
    assert items[0].quote_speaker == "牡蠣"
    assert features["m_1"].overall_score > 0.5

    # Anonymous quote must NEVER keep speaker name
    assert items[2].quote_text == "偷偷說這家海鮮超猛"
    assert items[2].is_anonymous_quote is True
    assert items[2].quote_speaker is None


def test_local_director_covers_clusters_and_respects_no_captions(tmp_path: Path):
    items = []
    feats = {}
    for cid in ["stop_01", "stop_02", "stop_03"]:
        for j in range(3):
            mid = f"{cid}_{j}"
            items.append(
                MediaItem(
                    media_id=mid,
                    file_path=tmp_path / f"{mid}.jpg",
                    media_type="photo",
                    width=1080,
                    height=1920,
                    cluster_id=cid,
                    spot_name=f"Place {cid}",
                    quote_text=f"留言 {mid}" if j == 0 else None,
                    quote_speaker="小花" if j == 0 else None,
                )
            )
            feats[mid] = VisionFeatures(media_id=mid, overall_score=0.9 if cid == "stop_01" else 0.5)

    plan = plan_duration(target_duration_sec=8.8, available_count=len(items), pace="balanced")
    director = LocalHeuristicDirector()

    edl_with_cap = director.direct(
        candidates=items,
        features=feats,
        music_library=[],
        duration_plan=plan,
        title="Trip",
        subtitle="",
        enable_captions=True,
    )
    chosen_clusters = {
        next(m.cluster_id for m in items if m.media_id == c.media_id) for c in edl_with_cap.clips
    }
    assert chosen_clusters == {"stop_01", "stop_02", "stop_03"}
    assert any(c.caption_text for c in edl_with_cap.clips) or len(edl_with_cap.story_cards) > 0

    edl_no_cap = director.direct(
        candidates=items,
        features=feats,
        music_library=[],
        duration_plan=plan,
        title="Trip",
        subtitle="",
        enable_captions=False,
    )
    assert all(c.caption_text is None for c in edl_no_cap.clips)
    assert len(edl_no_cap.story_cards) == 0


def test_sanitize_location_label_blocks_generic_shops_and_categories():
    from auto_video_editor.stages.geo_context import (
        is_generic_shop_or_category_label,
        sanitize_location_label,
    )

    bad_labels = [
        "日式丼飯與炒飯專賣店（伝説のすた丼屋）",
        "咖啡廳",
        "烘焙甜點",
        "拉麵店",
        "午餐時段",
    ]
    for lbl in bad_labels:
        assert is_generic_shop_or_category_label(lbl) or sanitize_location_label(lbl) is None
        assert sanitize_location_label(lbl) is None

    assert sanitize_location_label("札幌") == "札幌"
    assert sanitize_location_label("小樽運河") == "小樽運河"
    assert sanitize_location_label("白良濱白色沙灘") == "白良濱白色沙灘"


def test_area_clustering_merges_same_area_and_never_broadcasts_vision_shops(tmp_path: Path, monkeypatch):
    from auto_video_editor.stages import geo_context as gc

    t0 = datetime(2026, 12, 12, 9, 0, tzinfo=timezone.utc)
    # Two photos ~1.2 km apart in Sapporo, plus one photo 35 km away in Otaru
    items = [
        MediaItem(
            media_id="s1",
            file_path=tmp_path / "s1.jpg",
            media_type="photo",
            width=1080,
            height=1920,
            captured_at=t0,
            lat=43.0620,
            lng=141.3540,
            spot_name="日式丼飯與炒飯專賣店（伝説のすた丼屋）",
        ),
        MediaItem(
            media_id="s2",
            file_path=tmp_path / "s2.jpg",
            media_type="photo",
            width=1080,
            height=1920,
            captured_at=t0,
            lat=43.0520,
            lng=141.3540,
        ),
        MediaItem(
            media_id="o1",
            file_path=tmp_path / "o1.jpg",
            media_type="photo",
            width=1080,
            height=1920,
            captured_at=t0,
            lat=43.1907,
            lng=140.9947,
        ),
    ]
    features = {
        "s1": VisionFeatures(media_id="s1", landmarks=["伝説のすた丼屋"]),
        "s2": VisionFeatures(media_id="s2", landmarks=["CAFÉ de CRIE"]),
        "o1": VisionFeatures(media_id="o1", landmarks=["烘焙甜點"]),
    }

    def fake_reverse(lat: float, lng: float) -> str:
        return "小樽市" if lng < 141.1 else "札幌市"

    monkeypatch.setattr(gc, "_reverse_geocode_nominatim", fake_reverse)

    clusters = cluster_media_by_location(
        items,
        features,
        spots=[],
        radius_m=400.0,
        area_radius_m=2500.0,
        enable_reverse_geocode=True,
    )
    assert len(clusters) == 2
    assert items[0].cluster_id == items[1].cluster_id
    assert items[0].spot_name == "札幌市"
    assert items[1].spot_name == "札幌市"
    assert items[2].spot_name == "小樽市"
    assert items[2].cluster_id != items[0].cluster_id


def test_infer_locations_by_capture_time_matches_nearby_anchor_and_skips_conflicts(tmp_path: Path):
    from auto_video_editor.stages.geo_context import infer_locations_by_capture_time

    anchor_kotohira = MediaItem(
        media_id="a1",
        file_path=tmp_path / "a1.jpg",
        media_type="photo",
        width=1080,
        height=1920,
        captured_at=datetime(2026, 12, 18, 13, 15, 0),
        has_exif_captured_at=True,
        uploader="寶包",
        lat=34.183988,
        lng=133.809390,
        spot_name="金刀比羅宮",
        coord_source="mission_spot",
    )
    delayed_photo_near_kotohira = MediaItem(
        media_id="u1",
        file_path=tmp_path / "u1.jpg",
        media_type="photo",
        width=1080,
        height=1920,
        captured_at=datetime(2026, 12, 18, 13, 25, 0),
        has_exif_captured_at=True,
        uploader="寶包",
        lat=None,
        lng=None,
    )
    far_time_photo = MediaItem(
        media_id="u2",
        file_path=tmp_path / "u2.jpg",
        media_type="photo",
        width=1080,
        height=1920,
        captured_at=datetime(2026, 12, 18, 17, 0, 0),
        has_exif_captured_at=True,
        uploader="寶包",
        lat=None,
        lng=None,
    )
    # Two conflicting anchors >1 km apart near 15:00 -> must NOT guess
    anchor_c1 = MediaItem(
        media_id="c1",
        file_path=tmp_path / "c1.jpg",
        media_type="photo",
        width=1080,
        height=1920,
        captured_at=datetime(2026, 12, 18, 14, 55, 0),
        has_exif_captured_at=True,
        uploader="旅伴A",
        lat=34.166082,
        lng=133.884666,
        spot_name="國營讚岐滿濃公園",
        coord_source="mission_spot",
    )
    anchor_c2 = MediaItem(
        media_id="c2",
        file_path=tmp_path / "c2.jpg",
        media_type="photo",
        width=1080,
        height=1920,
        captured_at=datetime(2026, 12, 18, 15, 5, 0),
        has_exif_captured_at=True,
        uploader="旅伴B",
        lat=34.247056,
        lng=133.932912,
        spot_name="呆呆獸公園",
        coord_source="mission_spot",
    )
    ambiguous_photo = MediaItem(
        media_id="u3",
        file_path=tmp_path / "u3.jpg",
        media_type="photo",
        width=1080,
        height=1920,
        captured_at=datetime(2026, 12, 18, 15, 0, 0),
        has_exif_captured_at=True,
        uploader="旅伴C",
        lat=None,
        lng=None,
    )

    items = [anchor_kotohira, delayed_photo_near_kotohira, far_time_photo, anchor_c1, anchor_c2, ambiguous_photo]
    inferred = infer_locations_by_capture_time(items, max_time_diff_sec=1800.0)
    assert inferred == 1
    assert delayed_photo_near_kotohira.lat == anchor_kotohira.lat
    assert delayed_photo_near_kotohira.lng == anchor_kotohira.lng
    assert delayed_photo_near_kotohira.spot_name == "金刀比羅宮"
    assert delayed_photo_near_kotohira.coord_source == "time_inferred"
    assert far_time_photo.lat is None and far_time_photo.lng is None
    assert ambiguous_photo.lat is None and ambiguous_photo.lng is None
