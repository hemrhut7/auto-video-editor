from __future__ import annotations

import json
import math
import time
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Optional, TypeVar

from pydantic import BaseModel

from ..models import GeoCluster, MediaItem, QuoteEntry, SpotEntry, VisionFeatures

QUOTE_SCORE_BOOST = 0.25
_T = TypeVar("_T", bound=BaseModel)


def sanitize_location_label(label: Optional[str]) -> Optional[str]:
    """Normalize a place/landmark label and drop time-slot or generic travel labels."""
    text = str(label or "").strip()
    if not text or text.endswith("時段") or text == "旅途移動":
        return None
    return text


def haversine_meters(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Compute great-circle distance in meters between two WGS84 coordinates."""
    r = 6371000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lng2 - lng1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def _load_json_entries(path: Optional[Path], container_key: str, model_cls: type[_T]) -> list[_T]:
    if not path or not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    entries = raw.get(container_key, []) if isinstance(raw, dict) else raw
    out: list[_T] = []
    for entry in entries:
        try:
            out.append(model_cls(**entry))
        except Exception:
            continue
    return out


def load_spots_file(path: Optional[Path]) -> list[SpotEntry]:
    """Load spot entries from a JSON file (list or {'spots': [...]})"""
    return _load_json_entries(path, "spots", SpotEntry)


def load_quotes_file(path: Optional[Path]) -> list[QuoteEntry]:
    """Load message board quotes from a JSON file (list or {'quotes': [...]})"""
    return _load_json_entries(path, "quotes", QuoteEntry)


def apply_quote_score_boost(
    items: list[MediaItem],
    features: dict[str, VisionFeatures],
) -> None:
    """Apply consistent QUOTE_SCORE_BOOST to items that have an attached quote."""
    for item in items:
        if item.quote_text and item.media_id in features:
            features[item.media_id].overall_score = round(
                features[item.media_id].overall_score + QUOTE_SCORE_BOOST, 4
            )


def match_nearest_spot(
    lat: float,
    lng: float,
    spots: list[SpotEntry],
    radius_m: float = 400.0,
) -> Optional[str]:
    """Find the closest trip spot within radius_m."""
    best_name: Optional[str] = None
    best_dist = radius_m
    for spot in spots:
        dist = haversine_meters(lat, lng, spot.lat, spot.lng)
        if dist <= best_dist:
            best_dist = dist
            best_name = spot.name
    return best_name


def _reverse_geocode_nominatim(
    lat: float,
    lng: float,
    cache: dict[str, str],
) -> tuple[Optional[str], bool]:
    """Low-frequency cluster-centroid reverse geocode via OSM Nominatim with in-memory cache."""
    cache_key = f"{lat:.3f},{lng:.3f}"
    if cache_key in cache:
        return (cache[cache_key] or None), False

    query = urllib.parse.urlencode(
        {"format": "jsonv2", "lat": f"{lat:.6f}", "lon": f"{lng:.6f}", "zoom": "16", "accept-language": "zh-TW,en"}
    )
    url = f"https://nominatim.openstreetmap.org/reverse?{query}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "auto-video-editor/0.2 (travel highlight research)"},
    )
    name: Optional[str] = None
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        addr = payload.get("address", {}) if isinstance(payload, dict) else {}
        raw_name = (
            payload.get("name")
            or addr.get("tourism")
            or addr.get("attraction")
            or addr.get("park")
            or addr.get("suburb")
            or addr.get("city")
            or addr.get("town")
            or addr.get("county")
        )
        if raw_name:
            name = str(raw_name)
    except Exception:
        pass
    finally:
        # Always obey Nominatim's 1 req/sec rate limit and negative-cache misses
        cache[cache_key] = name or ""
        time.sleep(1.0)
    return name, True


def cluster_media_by_location(
    items: list[MediaItem],
    features: dict[str, VisionFeatures],
    spots: Optional[list[SpotEntry]] = None,
    radius_m: float = 400.0,
    enable_geocode: bool = False,
    cache_path: Optional[Path] = None,
) -> list[GeoCluster]:
    """
    Group media with GPS coordinates into spatial-temporal stops and resolve
    human-readable spot names via (1) spots.json, (2) Vision landmarks,
    and (3) optional cluster-centroid reverse geocoding.
    """
    spots_list = spots or []
    clusters: list[GeoCluster] = []

    for item in items:
        item.spot_name = sanitize_location_label(item.spot_name)
        if item.lat is None or item.lng is None:
            continue

        matched_spot = sanitize_location_label(match_nearest_spot(item.lat, item.lng, spots_list, radius_m=radius_m))
        if matched_spot:
            item.spot_name = matched_spot
            feat = features.get(item.media_id)
            if feat and matched_spot not in feat.landmarks:
                feat.landmarks.insert(0, matched_spot)

        target_cluster: Optional[GeoCluster] = None
        for cl in clusters:
            if haversine_meters(item.lat, item.lng, cl.center_lat, cl.center_lng) <= radius_m:
                target_cluster = cl
                break

        cluster_name = matched_spot or item.spot_name
        if target_cluster is None:
            cid = f"stop_{len(clusters) + 1:02d}"
            target_cluster = GeoCluster(
                cluster_id=cid,
                center_lat=item.lat,
                center_lng=item.lng,
                place_name=cluster_name,
                media_ids=[item.media_id],
            )
            clusters.append(target_cluster)
        else:
            n = len(target_cluster.media_ids)
            target_cluster.center_lat = round((target_cluster.center_lat * n + item.lat) / (n + 1), 6)
            target_cluster.center_lng = round((target_cluster.center_lng * n + item.lng) / (n + 1), 6)
            target_cluster.media_ids.append(item.media_id)
            if not target_cluster.place_name and cluster_name:
                target_cluster.place_name = cluster_name

        item.cluster_id = target_cluster.cluster_id

    # Enrich cluster place names from member spot_name, Vision landmarks, or Nominatim
    item_map = {m.media_id: m for m in items}
    geo_cache: dict[str, str] = {}
    cache_dirty = False
    if enable_geocode and cache_path and cache_path.exists():
        try:
            geo_cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            geo_cache = {}

    for cl in clusters:
        if not cl.place_name:
            for mid in cl.media_ids:
                m = item_map.get(mid)
                if m and m.spot_name:
                    cl.place_name = m.spot_name
                    break
        if not cl.place_name:
            for mid in cl.media_ids:
                feat = features.get(mid)
                if feat and feat.landmarks:
                    clean_lm = sanitize_location_label(feat.landmarks[0])
                    if clean_lm:
                        cl.place_name = clean_lm
                        break
        if not cl.place_name and enable_geocode:
            resolved, dirty = _reverse_geocode_nominatim(cl.center_lat, cl.center_lng, geo_cache)
            cl.place_name = sanitize_location_label(resolved)
            cache_dirty = cache_dirty or dirty
        if cl.place_name:
            for mid in cl.media_ids:
                m = item_map.get(mid)
                if m and not m.spot_name:
                    m.spot_name = cl.place_name

    if cache_dirty and cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(geo_cache, ensure_ascii=False, indent=2), encoding="utf-8")

    return clusters


def _quote_timestamp_sec(quote: QuoteEntry) -> Optional[float]:
    if quote.createdAtMs is not None:
        return quote.createdAtMs / 1000.0
    if quote.date:
        try:
            return datetime.fromisoformat(quote.date).timestamp()
        except Exception:
            pass
    return None


def _extract_quote_filenames(quote: QuoteEntry) -> set[str]:
    names = {Path(f).name.lower() for f in quote.media_files if f}
    for m in quote.media:
        if not isinstance(m, dict):
            continue
        for key in ("fileName", "filename", "name", "storagePath", "url"):
            val = m.get(key)
            if isinstance(val, str) and val:
                names.add(Path(val.split("?")[0]).name.lower())
    return names


def attach_quotes_to_media(
    items: list[MediaItem],
    features: dict[str, VisionFeatures],
    quotes: list[QuoteEntry],
    geo_radius_m: float = 300.0,
    time_window_sec: float = 1800.0,
) -> int:
    """
    Attach message board quotes to media items by exact filename or spatio-temporal proximity.
    Enforces anonymity when isAnonymous=True and boosts VisionFeatures.overall_score.
    """
    if not items or not quotes:
        return 0

    matched_count = 0
    by_filename: dict[str, list[MediaItem]] = {}
    by_stem: dict[str, list[MediaItem]] = {}
    for m in items:
        by_filename.setdefault(m.file_path.name.lower(), []).append(m)
        by_stem.setdefault(m.file_path.stem.lower(), []).append(m)

    for q in quotes:
        text = q.text.strip()
        if not text:
            continue

        targets: list[MediaItem] = []
        for fname in _extract_quote_filenames(q):
            matches = by_filename.get(fname) or by_stem.get(Path(fname).stem.lower()) or []
            for m in matches:
                if m not in targets:
                    targets.append(m)

        if not targets and q.lat is not None and q.lng is not None:
            q_ts = _quote_timestamp_sec(q)
            best_item: Optional[MediaItem] = None
            best_score = float("inf")
            for m in items:
                if m.lat is None or m.lng is None:
                    continue
                dist = haversine_meters(q.lat, q.lng, m.lat, m.lng)
                if dist > geo_radius_m:
                    continue
                if q_ts is not None and m.captured_at is not None:
                    dt = abs(q_ts - m.captured_at.timestamp())
                    if dt > time_window_sec:
                        continue
                    score = dist + dt * 0.2
                else:
                    score = dist
                if score < best_score:
                    best_score = score
                    best_item = m
            if best_item is not None:
                targets.append(best_item)

        for target in targets:
            if target.quote_text:
                continue
            target.quote_text = text
            target.is_anonymous_quote = bool(q.isAnonymous)
            # Strict privacy rule: never expose speaker name if anonymous
            target.quote_speaker = None if q.isAnonymous else (q.speaker.strip() or None)
            if not q.isAnonymous and target.quote_speaker and target.uploader == "Traveler":
                target.uploader = target.quote_speaker

            feat = features.get(target.media_id)
            if feat:
                feat.overall_score = round(feat.overall_score + QUOTE_SCORE_BOOST, 4)
            matched_count += 1

    return matched_count
