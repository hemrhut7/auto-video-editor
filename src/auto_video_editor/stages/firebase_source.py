from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from ..models import MediaItem, PipelineReport, QuoteEntry
from .loader import LocalFolderSource, MediaSource


def _extract_date_key(doc: dict[str, Any]) -> str:
    """Extract YYYY-MM-DD date key from quote or mission document."""
    for key in ("dateKey", "date"):
        val = str(doc.get(key) or "").strip()
        if len(val) >= 10 and val[4] in ("-", "/"):
            return val[:10].replace("/", "-")
    created_ms = doc.get("createdAtMs")
    if isinstance(created_ms, (int, float)) and created_ms > 0:
        return datetime.fromtimestamp(created_ms / 1000.0).strftime("%Y-%m-%d")
    return ""


def _collect_storage_entries(
    quotes_docs: list[dict[str, Any]],
    missions_docs: list[dict[str, Any]],
    date_keys: set[str],
) -> tuple[list[dict[str, Any]], list[QuoteEntry]]:
    """
    Collect internal GCS storagePath entries and QuoteEntry objects for target date_keys.
    Strictly enforces storagePath-only internal downloads (never public URLs) and
    never exposes recorder/authorTag for anonymous quotes.
    """
    media_entries: list[dict[str, Any]] = []
    quotes_out: list[QuoteEntry] = []
    seen_paths: set[str] = set()

    for q in quotes_docs:
        dk = _extract_date_key(q)
        if date_keys and dk not in date_keys:
            continue
        is_anon = bool(q.get("isAnonymous"))
        speaker = "" if is_anon else str(q.get("speaker") or q.get("recorder") or "").strip()
        text = str(q.get("text") or "").strip()
        lat = q.get("lat") if isinstance(q.get("lat"), (int, float)) else None
        lng = q.get("lng") if isinstance(q.get("lng"), (int, float)) else None

        attached_filenames: list[str] = []
        for m in q.get("media") or []:
            if not isinstance(m, dict):
                continue
            sp = str(m.get("storagePath") or "").strip()
            if not sp or sp in seen_paths:
                continue
            seen_paths.add(sp)
            local_name = Path(sp).name
            attached_filenames.append(local_name)
            media_entries.append(
                {
                    "storage_path": sp,
                    "uploader": "Traveler" if is_anon else (speaker or "Traveler"),
                    "lat": lat,
                    "lng": lng,
                    "is_anonymous": is_anon,
                }
            )

        if text:
            quotes_out.append(
                QuoteEntry(
                    id=str(q.get("id") or ""),
                    text=text,
                    speaker="" if is_anon else speaker,
                    isAnonymous=is_anon,
                    lat=lat,
                    lng=lng,
                    date=dk,
                    createdAtMs=q.get("createdAtMs") if isinstance(q.get("createdAtMs"), int) else None,
                    media_files=attached_filenames,
                )
            )

    for ms in missions_docs:
        dk = _extract_date_key(ms)
        if date_keys and dk not in date_keys:
            continue
        spot_name = str(ms.get("spotName") or "").strip()
        for sub in ms.get("submissions") or []:
            if not isinstance(sub, dict):
                continue
            sp = str(sub.get("storagePath") or "").strip()
            if not sp or sp in seen_paths:
                continue
            seen_paths.add(sp)
            media_entries.append(
                {
                    "storage_path": sp,
                    "uploader": str(sub.get("member") or "Traveler").strip() or "Traveler",
                    "lat": sub.get("lat") if isinstance(sub.get("lat"), (int, float)) else None,
                    "lng": sub.get("lng") if isinstance(sub.get("lng"), (int, float)) else None,
                    "spot_name": spot_name or None,
                    "is_anonymous": False,
                }
            )

    return media_entries, quotes_out


class FirebaseMediaSource(MediaSource):
    """
    Cloud Run Stage 1 adapter: reads quotes/missions from Firestore (/trips/{tripId}/...)
    and downloads raw media via GCP internal network using google-cloud-storage storagePath.
    """

    def __init__(
        self,
        trip_id: str,
        target_dates: list[str],
        bucket_name: str,
        firestore_client: Any = None,
        storage_client: Any = None,
        max_workers: int = 8,
    ) -> None:
        self.trip_id = trip_id
        self.target_dates = [d.strip() for d in target_dates if d.strip()]
        self.bucket_name = bucket_name
        self._db = firestore_client
        self._storage = storage_client
        self.max_workers = max_workers
        self.extracted_quotes: list[QuoteEntry] = []

    def _get_clients(self) -> tuple[Any, Any]:
        if self._db is None:
            from google.cloud import firestore

            self._db = firestore.Client()
        if self._storage is None:
            from google.cloud import storage

            self._storage = storage.Client()
        return self._db, self._storage

    def load_media(self, temp_dir: Path) -> list[MediaItem]:
        db, storage_client = self._get_clients()
        trip_doc = db.collection("trips").document(self.trip_id)
        quotes_docs = [d.to_dict() | {"id": d.id} for d in trip_doc.collection("quotes").stream()]
        missions_docs = [d.to_dict() | {"id": d.id} for d in trip_doc.collection("missions").stream()]

        entries, quotes = _collect_storage_entries(
            quotes_docs, missions_docs, set(self.target_dates)
        )
        self.extracted_quotes = quotes
        if not entries:
            return []

        raw_dir = temp_dir / "gcs_raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        bucket = storage_client.bucket(self.bucket_name)

        meta_by_filename: dict[str, dict[str, Any]] = {}

        def _download_one(idx_entry: tuple[int, dict[str, Any]]) -> None:
            idx, entry = idx_entry
            sp = entry["storage_path"]
            # Prefix index to prevent filename collisions across storage paths
            safe_name = f"{idx:04d}_{Path(sp).name}"
            dest = raw_dir / safe_name
            blob = bucket.blob(sp)
            blob.download_to_filename(str(dest))
            meta_by_filename[safe_name.lower()] = entry
            meta_by_filename[Path(sp).name.lower()] = entry

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            list(pool.map(_download_one, enumerate(entries, start=1)))

        items = LocalFolderSource(raw_dir).load_media(temp_dir)
        for item in items:
            meta = meta_by_filename.get(item.file_path.name.lower())
            if not meta:
                continue
            item.uploader = meta.get("uploader", item.uploader)
            if item.lat is None and meta.get("lat") is not None:
                item.lat = float(meta["lat"])
            if item.lng is None and meta.get("lng") is not None:
                item.lng = float(meta["lng"])
            if not item.spot_name and meta.get("spot_name"):
                item.spot_name = str(meta["spot_name"])
        return items


def resolve_pending_dates(
    db: Any,
    trip_id: str,
    target_date: str,
) -> list[str]:
    """Include prior deferred dates so insufficient days accumulate into the next trigger."""
    col = db.collection("trips").document(trip_id).collection("dailyHighlights")
    pending: set[str] = {target_date}
    for doc in col.stream():
        data = doc.to_dict() or {}
        if data.get("status") == "deferred":
            dk = str(data.get("dateKey") or doc.id).strip()
            if dk and dk <= target_date:
                pending.add(dk)
    return sorted(pending)


def publish_highlight_result(
    db: Any,
    storage_client: Any,
    bucket_name: str,
    trip_id: str,
    target_date: str,
    covered_dates: list[str],
    report: PipelineReport,
    title: str,
    subtitle: str,
) -> dict[str, Any]:
    """
    Stage 6: Upload rendered highlight video to trips/{tripId}/highlights/{target_date}.mp4
    over GCP internal network and write /trips/{tripId}/dailyHighlights/{target_date}.
    If deferred, record status='deferred' without uploading a video.
    """
    highlights_col = db.collection("trips").document(trip_id).collection("dailyHighlights")
    now_ms = int(time.time() * 1000)

    if report.status == "deferred" or not report.output_video_path:
        doc_payload = {
            "dateKey": target_date,
            "coveredDates": covered_dates,
            "status": "deferred",
            "deferReason": report.defer_reason,
            "deduplicatedCandidates": report.deduplicated_candidates,
            "requiredMinAssets": report.required_min_assets,
            "updatedAtMs": now_ms,
        }
        highlights_col.document(target_date).set(doc_payload, merge=True)
        return doc_payload

    storage_path = f"trips/{trip_id}/highlights/{target_date}.mp4"
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(storage_path)
    blob.cache_control = "public, max-age=86400"
    blob.upload_from_filename(str(report.output_video_path), content_type="video/mp4")

    doc_payload = {
        "dateKey": target_date,
        "coveredDates": covered_dates,
        "status": "ready",
        "title": title,
        "subtitle": subtitle,
        "storagePath": storage_path,
        "durationSec": report.actual_duration_sec,
        "targetDurationSec": report.target_duration_sec,
        "selectedClipCount": report.selected_clip_count,
        "bgmUsed": report.music_used,
        "bgmArtist": report.music_artist,
        "bgmLicenseNote": report.music_license_note,
        "bgmCredit": report.music_credit,
        "featuredLandmarks": report.featured_landmarks,
        "directorModelUsed": report.director_model_used,
        "updatedAtMs": now_ms,
    }
    highlights_col.document(target_date).set(doc_payload, merge=True)

    # Mark previously deferred dates as merged into this highlight
    for prev_date in covered_dates:
        if prev_date != target_date:
            highlights_col.document(prev_date).set(
                {"status": "merged", "mergedInto": target_date, "updatedAtMs": now_ms},
                merge=True,
            )

    return doc_payload
