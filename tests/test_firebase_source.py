from pathlib import Path
from unittest.mock import MagicMock

from auto_video_editor.models import PipelineReport
from auto_video_editor.stages.firebase_source import (
    _collect_storage_entries,
    publish_highlight_result,
    resolve_pending_dates,
)


def test_collect_storage_entries_uses_storage_path_and_hides_anonymous_author():
    quotes = [
        {
            "id": "q1",
            "date": "2027-05-16",
            "speaker": "無名",
            "recorder": "SecretName",
            "isAnonymous": True,
            "text": "秘密美食分享",
            "lat": 33.6826,
            "lng": 135.3435,
            "media": [
                {"storagePath": "trips/t1/media/quotes/a.jpg", "url": "https://public.invalid/a.jpg"},
                {"url": "https://public.invalid/no_storage_path.jpg"},
            ],
        },
        {
            "id": "q2",
            "date": "2027-05-15",
            "speaker": "Bob",
            "isAnonymous": False,
            "text": "前一天留言",
            "media": [{"storagePath": "trips/t1/media/quotes/old.jpg"}],
        },
    ]
    missions = [
        {
            "id": "m1",
            "dateKey": "2027-05-16",
            "spotName": "白良濱",
            "submissions": [
                {"member": "Alice", "storagePath": "trips/t1/media/missions/b.jpg", "lat": 33.682, "lng": 135.343}
            ],
        }
    ]

    entries, quote_objs = _collect_storage_entries(quotes, missions, {"2027-05-16"})
    assert [e["storage_path"] for e in entries] == [
        "trips/t1/media/quotes/a.jpg",
        "trips/t1/media/missions/b.jpg",
    ]
    assert entries[0]["uploader"] == "Traveler"
    assert len(quote_objs) == 1
    assert quote_objs[0].isAnonymous is True
    assert quote_objs[0].speaker == ""


def test_resolve_pending_dates_and_publish_merges_deferred_days(tmp_path: Path):
    fake_docs = {}

    class FakeDocRef:
        def __init__(self, doc_id):
            self.id = doc_id

        def set(self, data, merge=False):
            if merge and self.id in fake_docs:
                fake_docs[self.id].update(data)
            else:
                fake_docs[self.id] = dict(data)

    class FakeSnap:
        def __init__(self, doc_id, data):
            self.id = doc_id
            self._data = data

        def to_dict(self):
            return dict(self._data)

    class FakeCol:
        def document(self, doc_id):
            return FakeDocRef(doc_id)

        def stream(self):
            return [FakeSnap(k, v) for k, v in fake_docs.items()]

    fake_docs["2027-05-15"] = {"dateKey": "2027-05-15", "status": "deferred"}
    fake_docs["2027-05-14"] = {"dateKey": "2027-05-14", "status": "ready"}

    db = MagicMock()
    db.collection.return_value.document.return_value.collection.return_value = FakeCol()

    pending = resolve_pending_dates(db, "trip-x", "2027-05-16")
    assert pending == ["2027-05-15", "2027-05-16"]

    video_file = tmp_path / "Highlight.mp4"
    video_file.write_bytes(b"mp4bytes")
    storage_client = MagicMock()

    report = PipelineReport(
        status="rendered",
        output_video_path=video_file,
        target_duration_sec=30.0,
        actual_duration_sec=30.0,
        selected_clip_count=14,
        music_used="Bamboo Shadow Waltz",
        music_artist="Open Lo-Fi (CC0)",
        music_license_note="CC0 1.0 Universal",
        music_credit="Music: Bamboo Shadow Waltz — Open Lo-Fi (CC0) (CC0 1.0 Universal)",
        featured_landmarks=["白良濱"],
        director_model_used="gemini-4-hydrogen",
    )
    res = publish_highlight_result(
        db=db,
        storage_client=storage_client,
        bucket_name="my-bucket",
        trip_id="trip-x",
        target_date="2027-05-16",
        covered_dates=pending,
        report=report,
        title="Highlights",
        subtitle="Day 1-2",
    )
    assert res["status"] == "ready"
    assert res["storagePath"] == "trips/trip-x/highlights/2027-05-16.mp4"
    assert res["bgmCredit"] == report.music_credit
    assert fake_docs["2027-05-15"]["status"] == "merged"
    assert fake_docs["2027-05-15"]["mergedInto"] == "2027-05-16"


def test_resolve_cloud_run_dates_supports_explicit_target_dates():
    from auto_video_editor.cloud_run import resolve_cloud_run_dates

    fake_docs = {
        "2027-05-14": {"dateKey": "2027-05-14", "status": "deferred"},
    }

    class FakeSnap:
        def __init__(self, doc_id, data):
            self.id = doc_id
            self._data = data

        def to_dict(self):
            return dict(self._data)

    col = MagicMock()
    col.stream.return_value = [FakeSnap(k, v) for k, v in fake_docs.items()]
    db = MagicMock()
    db.collection.return_value.document.return_value.collection.return_value = col

    # Without TARGET_DATES -> falls back to TARGET_DATE + prior deferred dates
    primary, covered = resolve_cloud_run_dates(db, "trip-x", target_date_env="2027-05-16", target_dates_env="")
    assert primary == "2027-05-16"
    assert covered == ["2027-05-14", "2027-05-16"]

    # With TARGET_DATES -> uses explicit comma-separated dates
    primary2, covered2 = resolve_cloud_run_dates(
        db,
        "trip-x",
        target_date_env="",
        target_dates_env="2027-05-15, 2027-05-16",
    )
    assert primary2 == "2027-05-16"
    assert covered2 == ["2027-05-15", "2027-05-16"]


def test_incremental_collection_picks_up_late_prior_day_uploads_and_excludes_consumed():
    from auto_video_editor.stages.firebase_source import _collect_trip_highlight_inputs

    quotes_docs = [
        {
            "id": "q-old-consumed",
            "date": "2026-12-11",
            "speaker": "寶包",
            "text": "昨天的舊留言",
            "media": [{"storagePath": "trips/demo/media/quotes/old.jpg"}],
        },
        {
            "id": "q-late-upload",
            "date": "2026-12-11",
            "speaker": "腦辜",
            "text": "昨天23:30補傳的宵夜照！",
            "media": [{"storagePath": "trips/demo/media/quotes/late_2330.jpg"}],
        },
        {
            "id": "q-future",
            "date": "2026-12-13",
            "speaker": "寶包",
            "text": "明天的留言不應納入",
            "media": [{"storagePath": "trips/demo/media/quotes/future.jpg"}],
        },
    ]
    missions_docs = [
        {
            "id": "ms-1",
            "dateKey": "2026-12-12",
            "spotName": "網走監獄",
            "submissions": [
                {"storagePath": "trips/demo/media/missions/win.jpg", "author": "寶包", "rank": 1, "aiAwardTitle": "雪國構圖王"}
            ],
            "settlement": {
                "ranking": [{"rank": 1, "author": "寶包", "awardTitle": "雪國構圖王"}]
            },
        }
    ]
    menus_docs = [
        {
            "id": "menu-old",
            "date": "2026-12-11",
            "restaurantType": "舊餐廳",
            "mustTry": ["舊拉麵"],
        },
        {
            "id": "menu-new",
            "date": "2026-12-12",
            "restaurantType": "湯咖哩名店",
            "mustTry": ["招牌雞腿湯咖哩（¥1500）", "起司烤餅"],
            "summary": "必點：招牌雞腿湯咖哩",
        },
    ]

    entries, quotes, menus = _collect_trip_highlight_inputs(
        quotes_docs=quotes_docs,
        missions_docs=missions_docs,
        menus_docs=menus_docs,
        date_keys={"2026-12-12"},
        consumed_storage_paths={"trips/demo/media/quotes/old.jpg"},
        consumed_quote_ids={"q-old-consumed"},
        consumed_menu_ids={"menu-old"},
        incremental=True,
        upper_bound_date="2026-12-12",
    )

    paths = [e["storage_path"] for e in entries]
    assert "trips/demo/media/quotes/old.jpg" not in paths
    assert "trips/demo/media/quotes/future.jpg" not in paths
    assert "trips/demo/media/quotes/late_2330.jpg" in paths
    assert "trips/demo/media/missions/win.jpg" in paths

    win_entry = next(e for e in entries if e["storage_path"].endswith("win.jpg"))
    assert win_entry["award_title"] == "雪國構圖王"
    assert win_entry["award_rank"] == 1

    assert [q.id for q in quotes] == ["q-late-upload"]
    assert [m.id for m in menus] == ["menu-new"]
    assert menus[0].restaurantType == "湯咖哩名店"


def test_publish_highlight_result_persists_incremental_state(tmp_path: Path):
    from auto_video_editor.stages.firebase_source import (
        HIGHLIGHT_STATE_DOC_ID,
        publish_highlight_result,
    )

    video = tmp_path / "out.mp4"
    video.write_bytes(b"mp4-bytes")

    fake_docs = {}

    class FakeDocRef:
        def __init__(self, doc_id):
            self.doc_id = doc_id

        def set(self, data, merge=False):
            if merge and self.doc_id in fake_docs:
                fake_docs[self.doc_id].update(data)
            else:
                fake_docs[self.doc_id] = dict(data)

        def get(self):
            snap = MagicMock()
            snap.exists = self.doc_id in fake_docs
            snap.to_dict.return_value = dict(fake_docs.get(self.doc_id, {}))
            return snap

    col = MagicMock()
    col.document.side_effect = lambda doc_id: FakeDocRef(doc_id)
    db = MagicMock()
    db.collection.return_value.document.return_value.collection.return_value = col
    storage_client = MagicMock()

    report = PipelineReport(
        status="rendered",
        output_video_path=video,
        target_duration_sec=60.0,
        actual_duration_sec=59.5,
        selected_clip_count=20,
        story_cards_count=2,
        title="雪國湯咖哩遠征記",
        subtitle="12/07 ~ 12/12 網走到札幌",
        updated_story_summary="- 12/07~12/12：走訪網走監獄、旭山動物園並排隊兩小時半吃湯咖哩。",
    )

    res = publish_highlight_result(
        db=db,
        storage_client=storage_client,
        bucket_name="demo-bucket",
        trip_id="demo-trip",
        target_date="2026-12-12",
        covered_dates=["2026-12-12"],
        report=report,
        title="fallback",
        subtitle="fallback",
        scanned_storage_paths=["trips/demo-trip/media/quotes/a.jpg"],
        scanned_quote_ids=["q-1"],
        scanned_menu_ids=["menu-1"],
    )

    assert res["title"] == "雪國湯咖哩遠征記"
    assert res["storyCardsCount"] == 2
    state = fake_docs[HIGHLIGHT_STATE_DOC_ID]
    assert state["consumedStoragePaths"] == ["trips/demo-trip/media/quotes/a.jpg"]
    assert state["consumedQuoteIds"] == ["q-1"]
    assert state["consumedMenuIds"] == ["menu-1"]
    assert "湯咖哩" in state["tripStorySummary"]
    assert state["pastTitles"] == ["雪國湯咖哩遠征記"]


def test_exclude_consumed_explicit_dates_and_ready_doc_dedup(tmp_path: Path):
    from auto_video_editor.stages.firebase_source import (
        HIGHLIGHT_STATE_DOC_ID,
        _collect_trip_highlight_inputs,
        load_highlight_state,
        publish_highlight_result,
    )

    quotes = [
        {"id": "q1", "dateKey": "2026-12-12", "text": "Day2 quote 1", "media": [{"storagePath": "trips/t/media/q1.jpg"}]},
        {"id": "q2", "dateKey": "2026-12-12", "text": "Day2 quote 2", "media": [{"storagePath": "trips/t/media/q2.jpg"}]},
    ]
    missions = [
        {
            "id": "m1",
            "dateKey": "2026-12-12",
            "spotName": "午餐時段",
            "submissions": [
                {"author": "Alice", "storagePath": "trips/t/media/m_used.jpg"},
                {"author": "Bob", "storagePath": "trips/t/media/m_new.jpg"},
            ],
        }
    ]
    # Explicit date_keys run (incremental=False) with exclude_consumed=True must skip prior episode items
    entries, q_out, _ = _collect_trip_highlight_inputs(
        quotes_docs=quotes,
        missions_docs=missions,
        menus_docs=[],
        date_keys={"2026-12-12"},
        consumed_storage_paths={"trips/t/media/q1.jpg", "trips/t/media/m_used.jpg"},
        consumed_quote_ids={"q1"},
        incremental=False,
        exclude_consumed=True,
    )
    assert [e["storage_path"] for e in entries] == ["trips/t/media/q2.jpg", "trips/t/media/m_new.jpg"]
    assert [q.id for q in q_out] == ["q2"]
    assert entries[1]["spot_name"] is None  # "午餐時段" sanitized out

    # Mock Firestore collection where _state is missing/stale, but 2026-12-11 ready doc records usedStoragePaths
    fake_docs = {
        "2026-12-11": {
            "dateKey": "2026-12-11",
            "status": "ready",
            "usedStoragePaths": ["trips/t/media/ep1_a.jpg"],
            "scannedStoragePaths": ["trips/t/media/ep1_b.jpg"],
        },
        "2026-12-12": {
            "dateKey": "2026-12-12",
            "status": "ready",
            "usedStoragePaths": ["trips/t/media/ep2_self.jpg"],
        },
        HIGHLIGHT_STATE_DOC_ID: {"consumedStoragePaths": ["trips/t/media/from_state.jpg"]},
    }

    class _FakeSnap:
        def __init__(self, doc_id, data):
            self.id = doc_id
            self._data = data
            self.exists = data is not None

        def to_dict(self):
            return self._data

    class _FakeDocRef:
        def __init__(self, doc_id):
            self._doc_id = doc_id

        def get(self):
            return _FakeSnap(self._doc_id, fake_docs.get(self._doc_id))

        def set(self, payload, merge=True):
            fake_docs[self._doc_id] = {**fake_docs.get(self._doc_id, {}), **payload} if merge else payload

    class _FakeHighlightsCol:
        def document(self, doc_id):
            return _FakeDocRef(doc_id)

        def stream(self):
            return [_FakeSnap(k, v) for k, v in fake_docs.items()]

    db = MagicMock()
    db.collection.return_value.document.return_value.collection.return_value = _FakeHighlightsCol()

    state = load_highlight_state(db, "t", exclude_date_key="2026-12-12")
    assert set(state["consumedStoragePaths"]) == {
        "trips/t/media/from_state.jpg",
        "trips/t/media/ep1_a.jpg",
        "trips/t/media/ep1_b.jpg",
    }

    video = tmp_path / "ep2.mp4"
    video.write_bytes(b"mp4")
    res = publish_highlight_result(
        db=db,
        storage_client=MagicMock(),
        bucket_name="b",
        trip_id="t",
        target_date="2026-12-12",
        covered_dates=["2026-12-12"],
        report=PipelineReport(
            status="rendered",
            output_video_path=video,
            selected_storage_paths=["trips/t/media/ep2_self.jpg"],
        ),
        title="Ep2",
        subtitle="12/12",
        scanned_storage_paths=["trips/t/media/ep2_self.jpg", "trips/t/media/ep2_extra.jpg"],
    )
    assert res["usedStoragePaths"] == ["trips/t/media/ep2_self.jpg"]
    assert res["scannedStoragePaths"] == ["trips/t/media/ep2_self.jpg", "trips/t/media/ep2_extra.jpg"]


def test_collect_storage_entries_promotes_ai_menu_photos_with_place_labels():
    menus_docs = [
        {
            "id": "menu-1",
            "title": "札幌湯咖哩名店",
            "storeName": "日式丼飯與炒飯專賣店（伝説のすた丼屋）",
            "restaurantType": "湯咖哩",
            "storagePath": "trips/t/media/menus/curry.jpg",
            "lat": 43.062,
            "lng": 141.354,
            "author": "小明",
            "createdAt": "2026-12-12T12:00:00+09:00",
            "createdAtMs": 1797044400000,
        },
        {
            "id": "menu-2",
            "location": "函館朝市",
            "restaurantType": "海鮮丼",
            "previewPath": "trips/t/media/menus/don_preview.jpg",
            "createdAt": "2026-12-12T08:00:00+09:00",
            "createdAtMs": 1797030000000,
        },
        {
            "id": "menu-old",
            "restaurantType": "拉麵",
            "storagePath": "trips/t/media/menus/consumed.jpg",
            "createdAt": "2026-12-12T09:00:00+09:00",
        },
    ]

    entries, _quotes = _collect_storage_entries(
        quotes_docs=[],
        missions_docs=[],
        menus_docs=menus_docs,
        date_keys={"2026-12-12"},
        consumed_storage_paths={"trips/t/media/menus/consumed.jpg"},
        exclude_consumed=True,
    )

    by_path = {e["storage_path"]: e for e in entries}
    assert set(by_path.keys()) == {
        "trips/t/media/menus/curry.jpg",
        "trips/t/media/menus/don_preview.jpg",
    }
    # Small shop names / restaurantType / title must NEVER leak into spot_name
    assert by_path["trips/t/media/menus/curry.jpg"]["spot_name"] is None
    assert by_path["trips/t/media/menus/curry.jpg"]["lat"] == 43.062
    # Explicit sanitized location is preserved
    assert by_path["trips/t/media/menus/don_preview.jpg"]["spot_name"] == "函館朝市"


def test_stale_device_upload_coords_rejected_while_realtime_and_mission_spot_kept(tmp_path: Path):
    from datetime import datetime, timedelta, timezone
    from auto_video_editor.models import MediaItem
    from auto_video_editor.stages.firebase_source import (
        _collect_storage_entries,
        _should_trust_firestore_coords,
    )

    jst = timezone(timedelta(hours=9))
    # Photo taken at 16:05 JST at Ritsurin Garden, uploaded at 23:10 JST from K's Hotel (delayed > 30m)
    delayed_upload_ms = int(datetime(2026, 12, 16, 23, 10, 0, tzinfo=jst).timestamp() * 1000)
    realtime_upload_ms = int(datetime(2026, 12, 16, 16, 15, 0, tzinfo=jst).timestamp() * 1000)

    quotes = [
        {
            "id": "q-hotel-delayed",
            "date": "2026-12-16",
            "speaker": "寶包",
            "lat": 34.346573,
            "lng": 134.047588,
            "coordSource": "device",
            "createdAtMs": delayed_upload_ms,
            "media": [{"storagePath": "trips/t/media/quotes/delayed.jpg"}],
        },
        {
            "id": "q-realtime",
            "date": "2026-12-16",
            "speaker": "寶包",
            "lat": 34.3299,
            "lng": 134.0439,
            "coordSource": "device",
            "createdAtMs": realtime_upload_ms,
            "media": [{"storagePath": "trips/t/media/quotes/realtime.jpg"}],
        },
    ]
    missions = [
        {
            "id": "m-kotohira",
            "dateKey": "2026-12-16",
            "spotName": "金刀比羅宮",
            "submissions": [
                {
                    "member": "寶包",
                    "storagePath": "trips/t/media/missions/spot.jpg",
                    "lat": 34.183988,
                    "lng": 133.809390,
                    "coordSource": "mission_spot",
                    "createdAtMs": delayed_upload_ms,
                }
            ],
        }
    ]

    entries, _ = _collect_storage_entries(quotes, missions, {"2026-12-16"})
    by_path = {e["storage_path"]: e for e in entries}
    assert by_path["trips/t/media/quotes/delayed.jpg"]["coord_source"] == "device"
    assert by_path["trips/t/media/missions/spot.jpg"]["coord_source"] == "mission_spot"

    item_with_exif_time = MediaItem(
        media_id="m_1",
        file_path=tmp_path / "delayed.jpg",
        media_type="photo",
        width=1080,
        height=1920,
        captured_at=datetime(2026, 12, 16, 16, 5, 0),  # naive local JST from EXIF
        has_exif_captured_at=True,
    )
    # Delayed device upload (>30m gap) must NOT trust hotel device coordinates
    assert _should_trust_firestore_coords(
        item_with_exif_time, by_path["trips/t/media/quotes/delayed.jpg"], tz_offset_hours=9
    ) is False
    # Real-time device upload (10m gap) MUST trust device coordinates (even on UTC host)
    assert _should_trust_firestore_coords(
        item_with_exif_time, by_path["trips/t/media/quotes/realtime.jpg"], tz_offset_hours=9
    ) is True
    # Mission spot coordinates MUST still be trusted even when uploaded hours later
    assert _should_trust_firestore_coords(
        item_with_exif_time, by_path["trips/t/media/missions/spot.jpg"], tz_offset_hours=9
    ) is True


def test_firebase_media_source_drops_hotel_gps_and_infers_spot_by_capture_time(tmp_path: Path):
    from datetime import datetime, timedelta, timezone
    from PIL import Image
    from auto_video_editor.stages.firebase_source import FirebaseMediaSource

    jst = timezone(timedelta(hours=9))
    hotel_upload_ms = int(datetime(2026, 12, 18, 23, 15, 0, tzinfo=jst).timestamp() * 1000)

    def _make_jpg_bytes(dt_str: str) -> bytes:
        p = tmp_path / f"src_{dt_str.replace(':', '').replace(' ', '_')}.jpg"
        img = Image.new("RGB", (120, 160), (40, 80, 120))
        exif = img.getexif()
        exif[306] = dt_str
        img.save(p, format="JPEG", exif=exif)
        return p.read_bytes()

    bytes_map = {
        "trips/t1/media/quotes/kotohira_delayed.jpg": _make_jpg_bytes("2026:12:18 13:20:00"),
        "trips/t1/media/quotes/night_unrelated.jpg": _make_jpg_bytes("2026:12:18 19:00:00"),
        "trips/t1/media/missions/kotohira_mission.jpg": _make_jpg_bytes("2026:12:18 13:15:00"),
    }

    class FakeSnap:
        def __init__(self, doc_id, data):
            self.id = doc_id
            self._data = data

        def to_dict(self):
            return dict(self._data)

    quotes_snaps = [
        FakeSnap(
            "q1",
            {
                "date": "2026-12-18",
                "speaker": "寶包",
                "lat": 34.346573,
                "lng": 134.047588,
                "coordSource": "device",
                "createdAtMs": hotel_upload_ms,
                "media": [
                    {"storagePath": "trips/t1/media/quotes/kotohira_delayed.jpg"},
                    {"storagePath": "trips/t1/media/quotes/night_unrelated.jpg"},
                ],
            },
        )
    ]
    missions_snaps = [
        FakeSnap(
            "m1",
            {
                "dateKey": "2026-12-18",
                "spotName": "金刀比羅宮",
                "submissions": [
                    {
                        "member": "寶包",
                        "storagePath": "trips/t1/media/missions/kotohira_mission.jpg",
                        "lat": 34.183988,
                        "lng": 133.809390,
                        "coordSource": "mission_spot",
                        "createdAtMs": hotel_upload_ms,
                    }
                ],
            },
        )
    ]

    def _col(name):
        c = MagicMock()
        if name == "quotes":
            c.stream.return_value = quotes_snaps
        elif name == "missions":
            c.stream.return_value = missions_snaps
        else:
            c.stream.return_value = []
        return c

    trip_doc = MagicMock()
    trip_doc.collection.side_effect = _col
    db = MagicMock()
    db.collection.return_value.document.return_value = trip_doc

    class FakeBlob:
        def __init__(self, sp):
            self._sp = sp

        def download_to_filename(self, dest):
            Path(dest).write_bytes(bytes_map[self._sp])

    bucket = MagicMock()
    bucket.blob.side_effect = lambda sp: FakeBlob(sp)
    storage_client = MagicMock()
    storage_client.bucket.return_value = bucket

    src = FirebaseMediaSource(
        trip_id="t1",
        target_dates=["2026-12-18"],
        bucket_name="b",
        firestore_client=db,
        storage_client=storage_client,
        tz_offset_hours=9.0,
    )
    items = src.load_media(tmp_path / "work")
    by_sp = {m.storage_path: m for m in items}

    # Mission photo keeps mission_spot coordinates
    m_item = by_sp["trips/t1/media/missions/kotohira_mission.jpg"]
    assert m_item.lat == 34.183988 and m_item.lng == 133.809390

    # Delayed quote photo taken 5m after mission photo drops hotel GPS & infers 金刀比羅宮
    q_kotohira = by_sp["trips/t1/media/quotes/kotohira_delayed.jpg"]
    assert q_kotohira.lat == 34.183988 and q_kotohira.lng == 133.809390
    assert q_kotohira.spot_name == "金刀比羅宮"
    assert q_kotohira.coord_source == "time_inferred"

    # Delayed quote photo taken at 19:00 (no nearby anchor) drops hotel GPS and stays None (no false hotel label)
    q_night = by_sp["trips/t1/media/quotes/night_unrelated.jpg"]
    assert q_night.lat is None and q_night.lng is None


def test_trip_recap_guardrails_isolation_disqualified_filter_and_per_day_balance(tmp_path: Path):
    from datetime import datetime
    from auto_video_editor.cloud_run import resolve_cloud_run_dates
    from auto_video_editor.models import MediaItem, PipelineReport, VisionFeatures
    from auto_video_editor.pipeline import _attach_photos_to_route_points, _select_balanced_candidates_per_day
    from auto_video_editor.stages.firebase_source import (
        HIGHLIGHT_STATE_DOC_ID,
        TRIP_RECAP_DOC_ID,
        _collect_trip_highlight_inputs,
        load_highlight_state,
        publish_highlight_result,
    )
    from auto_video_editor.stages.renderer import _make_map_photo_pin_rgba

    # 1. resolve_cloud_run_dates must NOT inject 'trip_recap' into covered_dates
    primary, covered = resolve_cloud_run_dates(
        db=MagicMock(),
        trip_id="takamatsu-2026",
        target_date_env="trip_recap",
        target_dates_env="2026-12-16,2026-12-17,2026-12-18",
        highlight_mode="trip_recap",
    )
    assert primary == "trip_recap"
    assert covered == ["2026-12-16", "2026-12-17", "2026-12-18"]

    # 2. _collect_trip_highlight_inputs must exclude disqualified, isTestMission, and deleted quotes
    quotes_docs = [
        {"id": "q1", "date": "2026-12-16", "media": [{"storagePath": "trips/t/q1.jpg"}]},
        {"id": "q_del", "date": "2026-12-16", "deleted": True, "media": [{"storagePath": "trips/t/q_del.jpg"}]},
    ]
    missions_docs = [
        {
            "id": "m1",
            "dateKey": "2026-12-17",
            "submissions": [
                {"storagePath": "trips/t/m_ok.jpg", "author": "A"},
                {"storagePath": "trips/t/m_disq.jpg", "author": "B", "disqualified": True},
            ],
        },
        {
            "id": "m_test",
            "dateKey": "2026-12-17",
            "isTestMission": True,
            "submissions": [{"storagePath": "trips/t/m_test.jpg", "author": "C"}],
        },
    ]
    entries, _, _ = _collect_trip_highlight_inputs(
        quotes_docs=quotes_docs,
        missions_docs=missions_docs,
        menus_docs=[],
        date_keys={"2026-12-16", "2026-12-17"},
        exclude_consumed=False,
    )
    assert [e["storage_path"] for e in entries] == ["trips/t/q1.jpg", "trips/t/m_ok.jpg"]

    # 3. publish_highlight_result(kind='trip_recap') must NOT mark daily docs as 'merged' or mutate '_state'
    fake_docs = {
        "2026-12-16": {"dateKey": "2026-12-16", "status": "ready", "title": "2026.12.16 高松"},
        "2026-12-17": {"dateKey": "2026-12-17", "status": "ready", "title": "2026.12.17 小豆島"},
        HIGHLIGHT_STATE_DOC_ID: {
            "consumedStoragePaths": ["trips/t/q1.jpg"],
            "pastTitles": ["2026.12.16 高松"],
        },
    }

    class _Snap:
        def __init__(self, doc_id, data):
            self.id = doc_id
            self._data = data
            self.exists = data is not None

        def to_dict(self):
            return self._data

    class _DocRef:
        def __init__(self, doc_id):
            self._id = doc_id

        def get(self):
            return _Snap(self._id, fake_docs.get(self._id))

        def set(self, payload, merge=True):
            fake_docs[self._id] = {**fake_docs.get(self._id, {}), **payload} if merge else payload

    class _Col:
        def document(self, doc_id):
            return _DocRef(doc_id)

        def stream(self):
            return [_Snap(k, v) for k, v in fake_docs.items()]

    db = MagicMock()
    db.collection.return_value.document.return_value.collection.return_value = _Col()

    vid = tmp_path / "recap.mp4"
    vid.write_bytes(b"mp4")
    res = publish_highlight_result(
        db=db,
        storage_client=MagicMock(),
        bucket_name="b",
        trip_id="t",
        target_date=TRIP_RECAP_DOC_ID,
        covered_dates=["2026-12-16", "2026-12-17"],
        report=PipelineReport(
            status="rendered",
            output_video_path=vid,
            actual_duration_sec=75.0,
            target_duration_sec=75.0,
            selected_clip_count=20,
            title="2026.12.16-17 高松．小豆島",
            subtitle="2026.12.16-17",
            outro_style_used="journey_map_recap",
            selected_storage_paths=["trips/t/recap_only.jpg"],
        ),
        title="2026.12.16-17 高松．小豆島",
        subtitle="2026.12.16-17",
        kind="trip_recap",
        scanned_storage_paths=["trips/t/recap_only.jpg"],
    )
    assert res["kind"] == "trip_recap"
    assert fake_docs["2026-12-16"]["status"] == "ready"
    assert fake_docs["2026-12-17"]["status"] == "ready"
    assert fake_docs[HIGHLIGHT_STATE_DOC_ID]["consumedStoragePaths"] == ["trips/t/q1.jpg"]

    # load_highlight_state must ignore trip_recap doc
    st = load_highlight_state(db, "t")
    assert "trips/t/recap_only.jpg" not in st["consumedStoragePaths"]

    # 4. Balanced per-day candidate selection + route photo attachment + rounded photo pin
    from PIL import Image
    img = tmp_path / "thumb.jpg"
    Image.new("RGB", (200, 150), (40, 120, 200)).save(img)
    deduped = [
        MediaItem(media_id=f"d1_{i}", file_path=img, thumbnail_path=img, media_type="photo", width=200, height=150, captured_at=datetime(2026, 12, 16, 9 + i, 0), lat=34.33, lng=134.04, spot_name="栗林公園")
        for i in range(6)
    ] + [
        MediaItem(media_id=f"d2_{i}", file_path=img, thumbnail_path=img, media_type="photo", width=200, height=150, captured_at=datetime(2026, 12, 17, 9 + i, 0), lat=34.48, lng=134.19, spot_name="天使之路")
        for i in range(2)
    ]
    balanced = _select_balanced_candidates_per_day(deduped, 4, {})
    assert sum(1 for m in balanced if m.media_id.startswith("d1_")) == 2
    assert sum(1 for m in balanced if m.media_id.startswith("d2_")) == 2

    feats = {m.media_id: VisionFeatures(media_id=m.media_id, overall_score=0.8) for m in balanced}
    enriched = _attach_photos_to_route_points(
        [
            {"name": "栗林公園", "lat": 34.33, "lng": 134.04},
            {"name": "天使之路", "lat": 34.48, "lng": 134.19},
        ],
        balanced,
        feats,
    )
    assert enriched[0].get("photo_path") == str(img)
    assert enriched[1].get("photo_path") == str(img)
    pin_rgba = _make_map_photo_pin_rgba(img, size=80)
    assert pin_rgba is not None and pin_rgba.mode == "RGBA"


def test_ai_inferred_and_multi_photo_menu_coords_trusted(tmp_path: Path):
    from datetime import datetime, timedelta, timezone
    from auto_video_editor.models import MediaItem
    from auto_video_editor.stages.firebase_source import (
        _collect_storage_entries,
        _should_trust_firestore_coords,
    )

    jst = timezone(timedelta(hours=9))
    late_upload_ms = int(datetime(2026, 12, 19, 23, 30, 0, tzinfo=jst).timestamp() * 1000)
    morning_item = MediaItem(
        media_id="m1",
        file_path=tmp_path / "m1.jpg",
        media_type="photo",
        width=100,
        height=100,
        captured_at=datetime(2026, 12, 19, 10, 15, 0),
        has_exif_captured_at=True,
    )

    # Even when uploaded hours later at a hotel, ai_itinerary and ai_inferred MUST be trusted
    assert _should_trust_firestore_coords(
        morning_item,
        {"lat": 34.3298, "lng": 134.0445, "coord_source": "ai_itinerary", "created_at_ms": late_upload_ms},
    ) is True
    assert _should_trust_firestore_coords(
        morning_item,
        {"lat": 34.3460, "lng": 134.0494, "coord_source": "ai_inferred", "created_at_ms": late_upload_ms},
    ) is True

    # Multi-photo aiMenus should preserve per-photo coordinates and placeName
    entries, _ = _collect_storage_entries(
        quotes_docs=[],
        missions_docs=[],
        menus_docs=[
            {
                "id": "menu-multi",
                "author": "A",
                "createdAt": "2026-12-19T12:00:00+09:00",
                "createdAtMs": late_upload_ms,
                "photos": [
                    {
                        "storagePath": "trips/t/media/menus/p1.jpg",
                        "lat": 34.3460,
                        "lng": 134.0494,
                        "coordSource": "ai_inferred",
                        "placeName": "兵庫町商店街",
                    },
                    {
                        "storagePath": "trips/t/media/menus/p2.jpg",
                        "lat": 34.3298,
                        "lng": 134.0445,
                        "coordSource": "exif",
                    },
                ],
            }
        ],
        date_keys={"2026-12-19"},
    )
    by_path = {e["storage_path"]: e for e in entries}
    assert by_path["trips/t/media/menus/p1.jpg"]["coord_source"] == "ai_inferred"
    assert by_path["trips/t/media/menus/p1.jpg"]["lat"] == 34.3460
    assert by_path["trips/t/media/menus/p1.jpg"]["spot_name"] == "兵庫町商店街"
    assert by_path["trips/t/media/menus/p2.jpg"]["coord_source"] == "exif"
    assert by_path["trips/t/media/menus/p2.jpg"]["lat"] == 34.3298
