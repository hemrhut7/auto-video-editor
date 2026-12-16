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
