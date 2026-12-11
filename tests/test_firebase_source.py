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
