from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from ..models import MediaItem, MenuHighlightEntry, PipelineReport, QuoteEntry
from .geo_context import infer_locations_by_capture_time, sanitize_location_label
from .loader import LocalFolderSource, MediaSource

HIGHLIGHT_STATE_DOC_ID = "_state"
TRIP_RECAP_DOC_ID = "trip_recap"
MAX_TRIP_STORY_SUMMARY_CHARS = 800
MAX_PAST_TITLES = 15
_VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".webm"}
STALE_DEVICE_UPLOAD_DELAY_SEC = 1800.0


def _ms_to_local_naive(ms: float, tz_offset_hours: float = 9.0) -> datetime:
    tz = timezone(timedelta(hours=float(tz_offset_hours)))
    return datetime.fromtimestamp(float(ms) / 1000.0, tz=tz).replace(tzinfo=None)


def _should_trust_firestore_coords(
    item: MediaItem,
    meta: dict[str, Any],
    *,
    tz_offset_hours: float = 9.0,
    max_device_delay_sec: float = STALE_DEVICE_UPLOAD_DELAY_SEC,
) -> bool:
    """
    Decide whether Firestore upload coordinates should be applied to an item lacking EXIF GPS.
    - Explicit EXIF or mission spot coordinates are always trusted.
    - Device/upload-time GPS is rejected when the photo has a real EXIF capture timestamp
      that is more than max_device_delay_sec away from upload time (e.g. batch uploading back at a hotel).
    """
    if meta.get("lat") is None or meta.get("lng") is None:
        return False
    coord_source = str(meta.get("coord_source") or "").strip().lower()
    if coord_source in ("exif", "mission_spot", "simulated_gps", "ai_itinerary", "ai_inferred", "ai_area"):
        return True
    if item.has_exif_captured_at and item.captured_at is not None and meta.get("created_at_ms"):
        try:
            tz = timezone(timedelta(hours=float(tz_offset_hours)))
            uploaded_local = _ms_to_local_naive(float(meta["created_at_ms"]), tz_offset_hours)
            captured_local = (
                item.captured_at.astimezone(tz).replace(tzinfo=None)
                if item.captured_at.tzinfo is not None
                else item.captured_at
            )
            delay_sec = abs((uploaded_local - captured_local).total_seconds())
            if delay_sec > float(max_device_delay_sec):
                return False
        except Exception:
            pass
    return True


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


def _matches_date_scope(
    dk: str,
    date_keys: set[str],
    *,
    incremental: bool = False,
    upper_bound_date: str = "",
) -> bool:
    if incremental:
        if upper_bound_date and dk and dk > upper_bound_date:
            return False
        return True
    if date_keys and dk not in date_keys:
        return False
    return True


def _extract_mission_award_map(ms: dict[str, Any]) -> dict[str, tuple[int, str]]:
    """Build author -> (rank, awardTitle) map for settled Top 3 mission winners."""
    awards: dict[str, tuple[int, str]] = {}
    settlement = ms.get("settlement")
    if not isinstance(settlement, dict):
        return awards
    for entry in settlement.get("ranking") or []:
        if not isinstance(entry, dict):
            continue
        rank = entry.get("rank")
        if not isinstance(rank, int) or rank < 1 or rank > 3:
            continue
        author = str(entry.get("author") or "").strip()
        award_title = str(entry.get("awardTitle") or "").strip()
        if author and award_title and author not in awards:
            awards[author] = (rank, award_title)
    return awards


def _collect_storage_entries(
    quotes_docs: list[dict[str, Any]],
    missions_docs: list[dict[str, Any]],
    date_keys: set[str],
    *,
    consumed_storage_paths: Optional[set[str]] = None,
    consumed_quote_ids: Optional[set[str]] = None,
    consumed_menu_ids: Optional[set[str]] = None,
    menus_docs: Optional[list[dict[str, Any]]] = None,
    incremental: bool = False,
    upper_bound_date: str = "",
    exclude_consumed: Optional[bool] = None,
) -> tuple[list[dict[str, Any]], list[QuoteEntry]]:
    """
    Collect internal GCS storagePath entries and QuoteEntry objects for target scope.
    Strictly enforces storagePath-only internal downloads (never public URLs) and
    never exposes recorder/authorTag for anonymous quotes.
    """
    media_entries, quotes_out, _menus_out = _collect_trip_highlight_inputs(
        quotes_docs=quotes_docs,
        missions_docs=missions_docs,
        menus_docs=menus_docs or [],
        date_keys=date_keys,
        consumed_storage_paths=consumed_storage_paths,
        consumed_quote_ids=consumed_quote_ids,
        consumed_menu_ids=consumed_menu_ids,
        incremental=incremental,
        upper_bound_date=upper_bound_date,
        exclude_consumed=exclude_consumed,
    )
    return media_entries, quotes_out


def _collect_trip_highlight_inputs(
    quotes_docs: list[dict[str, Any]],
    missions_docs: list[dict[str, Any]],
    menus_docs: list[dict[str, Any]],
    date_keys: set[str],
    *,
    consumed_storage_paths: Optional[set[str]] = None,
    consumed_quote_ids: Optional[set[str]] = None,
    consumed_menu_ids: Optional[set[str]] = None,
    incremental: bool = False,
    upper_bound_date: str = "",
    exclude_consumed: Optional[bool] = None,
) -> tuple[list[dict[str, Any]], list[QuoteEntry], list[MenuHighlightEntry]]:
    """
    Collect unconsumed GCS storagePath entries, QuoteEntry objects, and MenuHighlightEntry objects.
    When incremental=True, pulls all items up to upper_bound_date; when effective_exclude is True,
    excludes already consumed items from prior episodes even in explicit date runs.
    """
    consumed_paths = consumed_storage_paths or set()
    consumed_quotes = consumed_quote_ids or set()
    consumed_menus = consumed_menu_ids or set()
    effective_exclude = incremental if exclude_consumed is None else bool(exclude_consumed)

    media_entries: list[dict[str, Any]] = []
    quotes_out: list[QuoteEntry] = []
    menus_out: list[MenuHighlightEntry] = []
    seen_paths: set[str] = set()

    for q in quotes_docs:
        if q.get("deleted"):
            continue
        dk = _extract_date_key(q)
        if not _matches_date_scope(dk, date_keys, incremental=incremental, upper_bound_date=upper_bound_date):
            continue
        qid = str(q.get("id") or "").strip()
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
            if not sp or sp in seen_paths or (effective_exclude and sp in consumed_paths):
                continue
            seen_paths.add(sp)
            local_name = Path(sp).name
            attached_filenames.append(local_name)
            m_lat = m.get("lat") if isinstance(m.get("lat"), (int, float)) else lat
            m_lng = m.get("lng") if isinstance(m.get("lng"), (int, float)) else lng
            m_coord_src = str(m.get("coordSource") or q.get("coordSource") or "").strip().lower()
            m_place = sanitize_location_label(m.get("placeName"))
            m_ts = (
                m.get("capturedAtMs")
                if isinstance(m.get("capturedAtMs"), (int, float))
                else (q.get("createdAtMs") if isinstance(q.get("createdAtMs"), (int, float)) else None)
            )
            media_entries.append(
                {
                    "storage_path": sp,
                    "uploader": "Traveler" if is_anon else (speaker or "Traveler"),
                    "lat": m_lat,
                    "lng": m_lng,
                    "coord_source": m_coord_src,
                    "spot_name": m_place or None,
                    "is_anonymous": is_anon,
                    "created_at_ms": m_ts,
                    "date_key": dk,
                    "has_quote": bool(text),
                }
            )

        if text and not (effective_exclude and qid and qid in consumed_quotes):
            quotes_out.append(
                QuoteEntry(
                    id=qid,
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
        if ms.get("isTestMission"):
            continue
        dk = _extract_date_key(ms)
        if not _matches_date_scope(dk, date_keys, incremental=incremental, upper_bound_date=upper_bound_date):
            continue
        spot_name = sanitize_location_label(ms.get("spotName")) or ""
        award_map = _extract_mission_award_map(ms)
        for sub in ms.get("submissions") or []:
            if not isinstance(sub, dict) or sub.get("disqualified"):
                continue
            sp = str(sub.get("storagePath") or "").strip()
            if not sp or sp in seen_paths or (effective_exclude and sp in consumed_paths):
                continue
            seen_paths.add(sp)
            uploader = str(sub.get("member") or sub.get("author") or "Traveler").strip() or "Traveler"
            sub_rank = sub.get("rank") if isinstance(sub.get("rank"), int) and 1 <= sub.get("rank") <= 3 else None
            sub_award = str(sub.get("aiAwardTitle") or "").strip() or None
            if not sub_award and uploader in award_map:
                sub_rank, sub_award = award_map[uploader]
            sub_coord_src = str(sub.get("coordSource") or "").strip().lower()
            sub_place = sanitize_location_label(sub.get("placeName")) or (
                spot_name if sub_coord_src in ("mission_spot", "simulated_gps") else ""
            )
            media_entries.append(
                {
                    "storage_path": sp,
                    "uploader": uploader,
                    "lat": sub.get("lat") if isinstance(sub.get("lat"), (int, float)) else None,
                    "lng": sub.get("lng") if isinstance(sub.get("lng"), (int, float)) else None,
                    "coord_source": sub_coord_src,
                    "spot_name": sub_place or None,
                    "is_anonymous": False,
                    "award_title": sub_award,
                    "award_rank": sub_rank,
                    "created_at_ms": sub.get("capturedAtMs") or sub.get("createdAtMs") or ms.get("createdAtMs") or ms.get("startsAt"),
                    "date_key": dk,
                }
            )

    for menu in menus_docs:
        dk = _extract_date_key(menu)
        if not _matches_date_scope(dk, date_keys, incremental=incremental, upper_bound_date=upper_bound_date):
            continue
        mid = str(menu.get("id") or "").strip()
        sp = str(menu.get("storagePath") or menu.get("previewPath") or "").strip()
        must_try = [str(x).strip() for x in (menu.get("mustTry") or []) if str(x).strip()]
        all_dishes = [str(x).strip() for x in (menu.get("allDishes") or []) if str(x).strip()]
        summary = str(menu.get("summary") or "").strip()
        rest_type = str(menu.get("restaurantType") or menu.get("title") or "").strip()
        # Only trust explicit geographic location/spotName; never leak restaurantType/storeName as a location badge
        loc_only = sanitize_location_label(menu.get("location") or menu.get("spotName"))
        uploader = str(menu.get("author") or "Traveler").strip() or "Traveler"
        lat = menu.get("lat") if isinstance(menu.get("lat"), (int, float)) else None
        lng = menu.get("lng") if isinstance(menu.get("lng"), (int, float)) else None
        created_ms = menu.get("createdAtMs") if isinstance(menu.get("createdAtMs"), (int, float)) else None

        menu_photos = [p for p in (menu.get("photos") or []) if isinstance(p, dict)]
        if menu_photos:
            for p in menu_photos:
                p_sp = str(p.get("storagePath") or p.get("previewPath") or "").strip()
                if not p_sp or p_sp in seen_paths or (effective_exclude and p_sp in consumed_paths):
                    continue
                seen_paths.add(p_sp)
                p_lat = p.get("lat") if isinstance(p.get("lat"), (int, float)) else lat
                p_lng = p.get("lng") if isinstance(p.get("lng"), (int, float)) else lng
                p_coord_src = str(p.get("coordSource") or menu.get("coordSource") or "").strip().lower()
                p_place = sanitize_location_label(p.get("placeName")) or loc_only
                p_ts = p.get("capturedAtMs") if isinstance(p.get("capturedAtMs"), (int, float)) else created_ms
                media_entries.append(
                    {
                        "storage_path": p_sp,
                        "uploader": uploader,
                        "lat": p_lat,
                        "lng": p_lng,
                        "coord_source": p_coord_src,
                        "spot_name": p_place or None,
                        "is_anonymous": False,
                        "created_at_ms": p_ts,
                        "date_key": dk,
                    }
                )
        elif sp and sp not in seen_paths and not (effective_exclude and sp in consumed_paths):
            seen_paths.add(sp)
            media_entries.append(
                {
                    "storage_path": sp,
                    "uploader": uploader,
                    "lat": lat,
                    "lng": lng,
                    "coord_source": str(menu.get("coordSource") or "").strip().lower(),
                    "spot_name": loc_only or None,
                    "is_anonymous": False,
                    "created_at_ms": created_ms,
                    "date_key": dk,
                }
            )

        if effective_exclude and mid and mid in consumed_menus:
            continue
        if not (rest_type or must_try or summary):
            continue
        menus_out.append(
            MenuHighlightEntry(
                id=mid,
                title=str(menu.get("title") or rest_type).strip(),
                restaurantType=rest_type,
                summary=summary,
                mustTry=must_try[:5],
                allDishes=all_dishes[:8],
                lat=lat,
                lng=lng,
                author=uploader,
                date=dk,
                createdAtMs=int(created_ms) if isinstance(created_ms, (int, float)) else None,
                storagePath=str(menu.get("storagePath") or "").strip(),
                previewPath=str(menu.get("previewPath") or "").strip(),
            )
        )

    return media_entries, quotes_out, menus_out


def extract_route_points_for_dates(
    daily_itinerary: Optional[dict[str, Any]],
    covered_dates: list[str],
) -> list[dict[str, Any]]:
    """Extract ordered main itinerary routePoints (name, lat, lng) for the target dates."""
    if not isinstance(daily_itinerary, dict) or not covered_dates:
        return []
    pts: list[dict[str, Any]] = []
    for dk in sorted(set(str(d).strip() for d in covered_dates if str(d).strip())):
        day_info = daily_itinerary.get(dk)
        if not isinstance(day_info, dict):
            continue
        for rp in day_info.get("routePoints") or []:
            if not isinstance(rp, dict):
                continue
            try:
                lat = float(rp.get("lat"))
                lng = float(rp.get("lng"))
            except (TypeError, ValueError):
                continue
            if not (-90.0 <= lat <= 90.0 and -180.0 <= lng <= 180.0) or (lat == 0.0 and lng == 0.0):
                continue
            if pts and abs(pts[-1]["lat"] - lat) < 0.0001 and abs(pts[-1]["lng"] - lng) < 0.0001:
                continue
            pts.append(
                {
                    "name": str(rp.get("name") or "").strip()[:24],
                    "lat": lat,
                    "lng": lng,
                }
            )
    return pts


def load_trip_visual_config(
    db: Any,
    storage_client: Any,
    bucket_name: str,
    trip_id: str,
    temp_dir: Path,
) -> dict[str, Any]:
    """Load trip themeColors, optional handdrawnMap, tzOffsetHours, and dailyItinerary from /trips/{tripId}.serverConfig."""
    out: dict[str, Any] = {
        "theme_primary_color": "",
        "theme_bg_color": "",
        "handdrawn_map_path": None,
        "handdrawn_map_bounds": None,
        "tz_offset_hours": 9.0,
        "daily_itinerary": {},
    }
    try:
        snap = db.collection("trips").document(trip_id).get()
        if not getattr(snap, "exists", False):
            return out
        srv = (snap.to_dict() or {}).get("serverConfig") or {}
        if not isinstance(srv, dict):
            return out
        if isinstance(srv.get("dailyItinerary"), dict):
            out["daily_itinerary"] = srv["dailyItinerary"]
        try:
            if srv.get("tzOffsetHours") is not None:
                out["tz_offset_hours"] = float(srv["tzOffsetHours"])
        except (TypeError, ValueError):
            pass
        tc = srv.get("themeColors") or {}
        if isinstance(tc, dict):
            out["theme_primary_color"] = str(tc.get("primary") or "").strip()
            out["theme_bg_color"] = str(tc.get("background") or "").strip()
        hd = srv.get("handdrawnMap") or {}
        if isinstance(hd, dict) and hd.get("storagePath") and isinstance(hd.get("bounds"), dict):
            b = hd["bounds"]
            if all(k in b for k in ("west", "east", "south", "north")):
                dest = temp_dir / "handdrawn_map.webp"
                bucket = storage_client.bucket(bucket_name)
                blob = bucket.blob(str(hd["storagePath"]))
                if blob.exists():
                    blob.download_to_filename(str(dest))
                    out["handdrawn_map_path"] = dest
                    out["handdrawn_map_bounds"] = {
                        "west": float(b["west"]),
                        "east": float(b["east"]),
                        "south": float(b["south"]),
                        "north": float(b["north"]),
                    }
    except Exception as exc:
        print(f"[load_trip_visual_config] skipped: {exc}")
    return out


def load_highlight_state(db: Any, trip_id: str, exclude_date_key: str = "") -> dict[str, Any]:
    """Load persistent incremental highlight state plus used/scanned paths from prior ready highlights."""
    default_state = {
        "consumedStoragePaths": [],
        "consumedQuoteIds": [],
        "consumedMenuIds": [],
        "tripStorySummary": "",
        "pastTitles": [],
        "lastReadyAtMs": 0,
    }
    col = db.collection("trips").document(trip_id).collection("dailyHighlights")
    data: dict[str, Any] = {}
    try:
        snap = col.document(HIGHLIGHT_STATE_DOC_ID).get()
        if getattr(snap, "exists", False):
            data = snap.to_dict() or {}
    except Exception:
        data = {}

    consumed_paths = {str(x) for x in (data.get("consumedStoragePaths") or []) if x}
    used_music_ids = [str(x).strip() for x in (data.get("usedMusicIds") or []) if str(x).strip()]
    try:
        for doc in col.stream():
            doc_id = str(getattr(doc, "id", "") or "")
            if not doc_id or doc_id == HIGHLIGHT_STATE_DOC_ID or (exclude_date_key and doc_id == exclude_date_key):
                continue
            doc_data = doc.to_dict() or {}
            if doc_data.get("status") != "ready":
                continue
            for m_key in ("bgmMusicId", "bgmUsed"):
                m_val = str(doc_data.get(m_key) or "").strip()
                if m_val and m_val not in used_music_ids:
                    used_music_ids.append(m_val)
            if doc_id == TRIP_RECAP_DOC_ID or doc_data.get("kind") == "trip_recap":
                continue
            doc_dk = str(doc_data.get("dateKey") or doc_id).strip()
            if exclude_date_key and doc_dk == exclude_date_key:
                continue
            for field in ("usedStoragePaths", "scannedStoragePaths"):
                for p in (doc_data.get(field) or []):
                    if p:
                        consumed_paths.add(str(p))
    except Exception:
        pass

    return {
        "consumedStoragePaths": sorted(consumed_paths),
        "consumedQuoteIds": [str(x) for x in (data.get("consumedQuoteIds") or []) if x],
        "consumedMenuIds": [str(x) for x in (data.get("consumedMenuIds") or []) if x],
        "tripStorySummary": str(data.get("tripStorySummary") or "").strip()[:MAX_TRIP_STORY_SUMMARY_CHARS],
        "pastTitles": [str(x).strip() for x in (data.get("pastTitles") or []) if str(x).strip()][-MAX_PAST_TITLES:],
        "usedOutroStyles": [str(x).strip() for x in (data.get("usedOutroStyles") or []) if str(x).strip()][-20:],
        "usedMusicIds": used_music_ids[-20:],
        "lastReadyAtMs": int(data.get("lastReadyAtMs") or 0),
    }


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
        incremental: bool = False,
        upper_bound_date: str = "",
        consumed_storage_paths: Optional[set[str]] = None,
        consumed_quote_ids: Optional[set[str]] = None,
        consumed_menu_ids: Optional[set[str]] = None,
        exclude_consumed: Optional[bool] = None,
        tz_offset_hours: float = 9.0,
        highlight_mode: str = "daily",
        max_per_day_downloads: Optional[int] = None,
    ) -> None:
        self.trip_id = trip_id
        self.target_dates = [d.strip() for d in target_dates if d.strip()]
        self.bucket_name = bucket_name
        self._db = firestore_client
        self._storage = storage_client
        self.max_workers = max_workers
        self.tz_offset_hours = float(tz_offset_hours)
        self.highlight_mode = str(highlight_mode or "daily").strip().lower()
        self.max_per_day_downloads = max_per_day_downloads
        self.incremental = incremental
        self.exclude_consumed = incremental if exclude_consumed is None else bool(exclude_consumed)
        self.upper_bound_date = upper_bound_date or (self.target_dates[-1] if self.target_dates else "")
        self.consumed_storage_paths: set[str] = set(consumed_storage_paths or set())
        self.consumed_quote_ids: set[str] = set(consumed_quote_ids or set())
        self.consumed_menu_ids: set[str] = set(consumed_menu_ids or set())
        self.extracted_quotes: list[QuoteEntry] = []
        self.extracted_menus: list[MenuHighlightEntry] = []
        self.scanned_storage_paths: list[str] = []
        self.scanned_quote_ids: list[str] = []
        self.scanned_menu_ids: list[str] = []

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
        try:
            menus_docs = [d.to_dict() | {"id": d.id} for d in trip_doc.collection("aiMenus").stream()]
        except Exception:
            menus_docs = []

        entries, quotes, menus = _collect_trip_highlight_inputs(
            quotes_docs=quotes_docs,
            missions_docs=missions_docs,
            menus_docs=menus_docs,
            date_keys=set(self.target_dates),
            consumed_storage_paths=self.consumed_storage_paths,
            consumed_quote_ids=self.consumed_quote_ids,
            consumed_menu_ids=self.consumed_menu_ids,
            incremental=self.incremental,
            upper_bound_date=self.upper_bound_date,
            exclude_consumed=self.exclude_consumed,
        )
        self.extracted_quotes = quotes
        self.extracted_menus = menus
        if self.highlight_mode == "trip_recap" or (self.max_per_day_downloads and self.max_per_day_downloads > 0):
            per_day_cap = int(self.max_per_day_downloads or 18)
            entries = _select_balanced_entries_per_day(entries, max_per_day=per_day_cap, max_videos_per_day=4)
        self.scanned_storage_paths = [e["storage_path"] for e in entries if e.get("storage_path")]
        self.scanned_quote_ids = [q.id for q in quotes if q.id]
        self.scanned_menu_ids = [m.id for m in menus if m.id]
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

        items = LocalFolderSource(raw_dir, tz_offset_hours=self.tz_offset_hours).load_media(temp_dir)
        for item in items:
            meta = meta_by_filename.get(item.file_path.name.lower())
            if not meta:
                continue
            if meta.get("storage_path"):
                item.storage_path = str(meta["storage_path"])
            item.uploader = meta.get("uploader", item.uploader)
            if (item.captured_at is None or not item.has_exif_captured_at) and meta.get("created_at_ms"):
                try:
                    item.captured_at = _ms_to_local_naive(float(meta["created_at_ms"]), self.tz_offset_hours)
                except Exception:
                    pass
            if item.lat is None or item.lng is None:
                if _should_trust_firestore_coords(item, meta, tz_offset_hours=self.tz_offset_hours):
                    item.lat = float(meta["lat"])
                    item.lng = float(meta["lng"])
                    item.coord_source = str(meta.get("coord_source") or "firestore").strip().lower()
            if not item.spot_name and meta.get("spot_name"):
                item.spot_name = str(meta["spot_name"])
            if meta.get("award_title"):
                item.award_title = str(meta["award_title"])
            if meta.get("award_rank") is not None:
                item.award_rank = int(meta["award_rank"])

        infer_locations_by_capture_time(items)
        items.sort(key=lambda m: m.captured_at or datetime.min)
        return items


def _select_balanced_entries_per_day(
    entries: list[dict[str, Any]],
    *,
    max_per_day: int = 18,
    max_videos_per_day: int = 4,
) -> list[dict[str, Any]]:
    """
    Pre-select a balanced per-day subset of Firestore media entries before GCS download
    so full-trip recaps stay within Cloud Run /tmp (tmpfs) memory limits while preserving every day.
    Prioritizes mission award winners, quote-attached media, and evenly distributed items.
    """
    if not entries or max_per_day <= 0:
        return list(entries)
    by_day: dict[str, list[dict[str, Any]]] = {}
    for entry in entries:
        dk = str(entry.get("date_key") or "__unknown__").strip() or "__unknown__"
        by_day.setdefault(dk, []).append(entry)

    selected: list[dict[str, Any]] = []
    for dk in sorted(by_day.keys()):
        day_items = list(by_day[dk])
        if len(day_items) <= max_per_day:
            vids = 0
            for e in day_items:
                is_vid = Path(str(e.get("storage_path") or "")).suffix.lower() in _VIDEO_EXTS
                if is_vid:
                    if vids >= max_videos_per_day:
                        continue
                    vids += 1
                selected.append(e)
            continue

        day_items.sort(
            key=lambda e: (
                1 if e.get("award_rank") in (1, 2, 3) else 0,
                1 if e.get("has_quote") else 0,
                1 if e.get("spot_name") else 0,
                -(float(e.get("created_at_ms") or 0.0)),
            ),
            reverse=True,
        )
        picked_day: list[dict[str, Any]] = []
        vids = 0
        for e in day_items:
            if len(picked_day) >= max_per_day:
                break
            is_vid = Path(str(e.get("storage_path") or "")).suffix.lower() in _VIDEO_EXTS
            if is_vid:
                if vids >= max_videos_per_day:
                    continue
                vids += 1
            picked_day.append(e)
        selected.extend(picked_day)
    return selected


def resolve_pending_dates(
    db: Any,
    trip_id: str,
    target_date: str,
) -> list[str]:
    """Include prior deferred dates so insufficient days accumulate into the next trigger."""
    col = db.collection("trips").document(trip_id).collection("dailyHighlights")
    pending: set[str] = {target_date}
    for doc in col.stream():
        doc_id = str(getattr(doc, "id", "") or "")
        if doc_id in (HIGHLIGHT_STATE_DOC_ID, TRIP_RECAP_DOC_ID):
            continue
        data = doc.to_dict() or {}
        if data.get("kind") == "trip_recap":
            continue
        if data.get("status") == "deferred":
            dk = str(data.get("dateKey") or doc.id).strip()
            if dk and dk <= target_date:
                pending.add(dk)
    return sorted(pending)


def resolve_non_overwrite_doc_id(
    db: Any,
    trip_id: str,
    base_doc_id: str,
) -> tuple[str, Optional[int]]:
    """
    When NO_OVERWRITE=1 is enabled without an explicit OUTPUT_DOC_ID, pick the next
    available versioned document ID ({base_doc_id}_v2, _v3, ...) if {base_doc_id}
    already exists with status == 'ready'.
    """
    clean_base = str(base_doc_id or "").strip() or TRIP_RECAP_DOC_ID
    highlights_col = db.collection("trips").document(trip_id).collection("dailyHighlights")
    try:
        snap = highlights_col.document(clean_base).get()
        if not getattr(snap, "exists", False):
            return clean_base, None
        data = snap.to_dict() or {}
        if data.get("status") != "ready" and not data.get("storagePath"):
            return clean_base, None
    except Exception:
        return clean_base, None

    for ver in range(2, 100):
        candidate = f"{clean_base}_v{ver}"
        try:
            c_snap = highlights_col.document(candidate).get()
            if not getattr(c_snap, "exists", False):
                return candidate, ver
            c_data = c_snap.to_dict() or {}
            if c_data.get("status") != "ready" and not c_data.get("storagePath"):
                return candidate, ver
        except Exception:
            return candidate, ver
    fallback_id = f"{clean_base}_{int(time.time())}"
    return fallback_id, None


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
    *,
    kind: str = "daily",
    scanned_storage_paths: Optional[list[str]] = None,
    scanned_quote_ids: Optional[list[str]] = None,
    scanned_menu_ids: Optional[list[str]] = None,
    suppress_push: bool = False,
    skip_state_update: bool = False,
    version_number: Optional[int] = None,
) -> dict[str, Any]:
    """
    Stage 6: Upload rendered highlight video to trips/{tripId}/highlights/{target_date}.mp4
    over GCP internal network and write /trips/{tripId}/dailyHighlights/{target_date}.
    If deferred, record status='deferred' without uploading a video.
    When kind == 'trip_recap' or skip_state_update == True, never overwrites daily highlights
    to 'merged' and never pollutes '_state'.
    """
    highlights_col = db.collection("trips").document(trip_id).collection("dailyHighlights")
    now_ms = int(time.time() * 1000)
    is_recap = (
        str(kind or "daily").strip().lower() == "trip_recap"
        or str(target_date).startswith(TRIP_RECAP_DOC_ID)
    )
    effective_kind = "trip_recap" if is_recap else "daily"

    if report.status == "deferred" or not report.output_video_path:
        doc_payload = {
            "dateKey": target_date,
            "kind": effective_kind,
            "coveredDates": covered_dates,
            "status": "deferred",
            "deferReason": report.defer_reason,
            "deduplicatedCandidates": report.deduplicated_candidates,
            "requiredMinAssets": report.required_min_assets,
            "updatedAtMs": now_ms,
        }
        if suppress_push:
            doc_payload["suppressPush"] = True
        highlights_col.document(target_date).set(doc_payload, merge=True)
        return doc_payload

    storage_path = f"trips/{trip_id}/highlights/{target_date}.mp4"
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(storage_path)
    blob.cache_control = "public, max-age=86400"
    blob.upload_from_filename(str(report.output_video_path), content_type="video/mp4")

    final_title = (report.title or "").strip() or title
    final_subtitle = (report.subtitle or "").strip() or subtitle
    doc_payload: dict[str, Any] = {
        "dateKey": target_date,
        "kind": effective_kind,
        "coveredDates": covered_dates,
        "status": "ready",
        "title": final_title,
        "subtitle": final_subtitle,
        "storagePath": storage_path,
        "durationSec": report.actual_duration_sec,
        "targetDurationSec": report.target_duration_sec,
        "selectedClipCount": report.selected_clip_count,
        "storyCardsCount": report.story_cards_count,
        "bgmMusicId": report.music_id,
        "bgmUsed": report.music_used,
        "bgmArtist": report.music_artist,
        "bgmLicenseNote": report.music_license_note,
        "bgmCredit": report.music_credit,
        "featuredLandmarks": report.featured_landmarks,
        "directorModelUsed": report.director_model_used,
        "outroStyleUsed": report.outro_style_used,
        "usedStoragePaths": list(report.selected_storage_paths or []),
        "scannedStoragePaths": list(scanned_storage_paths or []),
        "updatedAtMs": now_ms,
    }
    if suppress_push:
        doc_payload["suppressPush"] = True
    if version_number is not None:
        doc_payload["version"] = int(version_number)
    highlights_col.document(target_date).set(doc_payload, merge=True)

    if is_recap or skip_state_update:
        return doc_payload

    # Mark previously deferred dates as merged into this highlight
    for prev_date in covered_dates:
        if prev_date != target_date:
            highlights_col.document(prev_date).set(
                {"status": "merged", "mergedInto": target_date, "updatedAtMs": now_ms},
                merge=True,
            )

    # Persist incremental consumed IDs and rolling trip story summary into _state
    try:
        prev_state = load_highlight_state(db, trip_id)
        merged_paths = sorted(set(prev_state["consumedStoragePaths"]) | set(scanned_storage_paths or []))
        merged_quotes = sorted(set(prev_state["consumedQuoteIds"]) | set(scanned_quote_ids or []))
        merged_menus = sorted(set(prev_state["consumedMenuIds"]) | set(scanned_menu_ids or []))
        next_summary = (report.updated_story_summary or "").strip() or prev_state["tripStorySummary"]
        past_titles = list(prev_state["pastTitles"])
        if final_title and (not past_titles or past_titles[-1] != final_title):
            past_titles.append(final_title)
        used_outro_styles = list(prev_state.get("usedOutroStyles") or [])
        if report.outro_style_used:
            used_outro_styles.append(str(report.outro_style_used).strip())
        used_music_ids = list(prev_state.get("usedMusicIds") or [])
        if report.music_id:
            used_music_ids.append(str(report.music_id).strip())
        elif report.music_used and report.music_used != "none":
            used_music_ids.append(str(report.music_used).strip())
        highlights_col.document(HIGHLIGHT_STATE_DOC_ID).set(
            {
                "consumedStoragePaths": merged_paths,
                "consumedQuoteIds": merged_quotes,
                "consumedMenuIds": merged_menus,
                "tripStorySummary": next_summary[:MAX_TRIP_STORY_SUMMARY_CHARS],
                "pastTitles": past_titles[-MAX_PAST_TITLES:],
                "usedOutroStyles": used_outro_styles[-20:],
                "usedMusicIds": used_music_ids[-20:],
                "lastReadyAtMs": now_ms,
                "updatedAtMs": now_ms,
            },
            merge=True,
        )
    except Exception as exc:
        print(f"[publish_highlight_result] _state update skipped: {exc}")

    return doc_payload
