from __future__ import annotations

import json
import math
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

from .config import DEFAULT_GEMINI_FALLBACK_CHAIN, PACE_MAP_TRANSITION_SECONDS, PipelineConfig
from .duration import (
    plan_duration,
    plan_dynamic_duration,
    resolve_auto_duration,
    resolve_day_scaled_duration_bounds,
)
from .models import AudioPlan, MapTransition, MediaItem, MenuHighlightEntry, MusicTrack, PipelineReport
from .stages.audio import analyze_audio_and_snap_edl
from .stages.decision_curator import DecisionCurator
from .stages.director import (
    GeminiDirector,
    LocalHeuristicDirector,
    format_highlight_title,
    load_music_library,
    rescale_clips_protecting_videos,
)
from .stages.video_selector import VideoSegmentSelector
from .stages.geo_context import (
    apply_quote_score_boost,
    attach_quotes_to_media,
    cluster_media_by_location,
    enforce_traditional_chinese_labels,
    load_quotes_file,
    load_spots_file,
    sanitize_location_label,
)
from .stages.loader import LocalFolderSource, MediaSource
from .stages.renderer import render_highlight_video, select_outro_style
from .stages.vision import GCPVisionAnalyzer, LocalVisionAnalyzer, deduplicate_and_filter


def format_music_credit(track: Optional[MusicTrack]) -> str:
    """Format concise copyright/attribution string for video outro and reports."""
    if not track:
        return ""
    parts = [f"Music: {track.title}"]
    if track.artist:
        parts[0] = f"Music: {track.title} — {track.artist}"
    if track.license_note:
        parts.append(f"({track.license_note})")
    return " ".join(parts)


def _write_deferred_report(
    config: PipelineConfig,
    defer_reason: str,
    total_raw_media: int,
    deduplicated_candidates: int,
    *,
    decision_curation_enabled: bool = False,
    decision_junk_filtered_count: int = 0,
) -> PipelineReport:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = config.output_dir / f"report_deferred_{timestamp}.json"
    report = PipelineReport(
        status="deferred",
        defer_reason=defer_reason,
        total_raw_media=total_raw_media,
        deduplicated_candidates=deduplicated_candidates,
        required_min_assets=config.min_assets_30s,
        vision_backend=config.vision_backend,
        director_backend=config.director_backend,
        decision_curation_enabled=decision_curation_enabled,
        decision_junk_filtered_count=decision_junk_filtered_count,
    )
    report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report


def _haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def _in_bounds(lat: Optional[float], lng: Optional[float], bounds: dict[str, float]) -> bool:
    if lat is None or lng is None:
        return False
    return bounds["south"] <= lat <= bounds["north"] and bounds["west"] <= lng <= bounds["east"]


def _clip_ts_sec(item: Optional[MediaItem]) -> Optional[float]:
    if item is None or item.captured_at is None:
        return None
    dt = item.captured_at
    if dt.tzinfo is not None:
        return dt.replace(tzinfo=None).timestamp()
    return dt.timestamp()


def _detect_teleport_clip_indices(
    clips: list,
    media_map: dict,
    *,
    min_jump_km: float = 10.0,
    max_bracket_dist_km: float = 10.0,
    max_spike_minutes: float = 25.0,
    max_speed_kmh: float = 150.0,
) -> set[int]:
    """
    Detect isolated GPS teleport spikes (B -> glitch -> B) where a single clip jumps >= min_jump_km
    away from two closely located bracketing clips (<= max_bracket_dist_km apart) in an
    impossibly short time window. Preserves real A -> B -> C day trips with plausible travel times.
    """
    geo_indices = [
        idx
        for idx, c in enumerate(clips)
        if (m := media_map.get(c.media_id)) is not None and m.lat is not None and m.lng is not None
    ]
    outliers: set[int] = set()
    for pos in range(1, len(geo_indices) - 1):
        i_prev, i_cur, i_next = geo_indices[pos - 1], geo_indices[pos], geo_indices[pos + 1]
        m_prev = media_map[clips[i_prev].media_id]
        m_cur = media_map[clips[i_cur].media_id]
        m_next = media_map[clips[i_next].media_id]

        d_bracket = _haversine_km(m_prev.lat, m_prev.lng, m_next.lat, m_next.lng)
        if d_bracket > max_bracket_dist_km:
            continue
        d_in = _haversine_km(m_prev.lat, m_prev.lng, m_cur.lat, m_cur.lng)
        d_out = _haversine_km(m_cur.lat, m_cur.lng, m_next.lat, m_next.lng)
        if d_in < min_jump_km or d_out < min_jump_km:
            continue

        t_prev = _clip_ts_sec(m_prev)
        t_cur = _clip_ts_sec(m_cur)
        t_next = _clip_ts_sec(m_next)
        if t_prev is None or t_cur is None or t_next is None:
            continue
        total_min = abs(t_next - t_prev) / 60.0
        dt_in_hr = max(1e-6, abs(t_cur - t_prev) / 3600.0)
        dt_out_hr = max(1e-6, abs(t_next - t_cur) / 3600.0)
        if total_min <= max_spike_minutes or (d_in / dt_in_hr > max_speed_kmh and d_out / dt_out_hr > max_speed_kmh):
            outliers.add(i_cur)
    return outliers


def _validate_map_transitions_with_ai(
    candidate_metas: list[dict[str, Any]],
    api_key: Optional[str],
    *,
    model_chain: Optional[list[str]] = None,
    trip_story_summary: str = "",
) -> Optional[list[int]]:
    """
    Ask Gemini to review candidate map transitions (especially A -> B -> C return trips) and return
    the approved 0-based indices. Returns None on failure so caller falls back to physical heuristics.
    """
    if not candidate_metas or not api_key:
        return None
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    models = list(dict.fromkeys((model_chain or []) + DEFAULT_GEMINI_FALLBACK_CHAIN))
    prompt = (
        "你是旅遊路線審核專家。以下是依據照片／影片時間軸產生的候選跨區地圖轉場清單。\n"
        "請判斷哪些轉場屬於「合理的真實旅遊移動」（包含合理的當日或跨日折返行程，例如早上從 A 區出發 -> 白天去 B 區 -> 傍晚返回 A 區或飯店附近 C 區），"
        "並剔除明顯屬於 GPS 飄移、補傳錯位或物理上不合理的假轉場。\n"
        "請回傳純 JSON 物件：{\"approved_indices\": [0, 1, ...]}（保留合理轉場的 0-based index）。\n"
        f"{f'旅程背景摘要：{trip_story_summary[:300]}' if trip_story_summary else ''}\n"
        f"候選轉場清單 (JSON)：\n{json.dumps(candidate_metas, ensure_ascii=False, indent=2)}"
    )
    for candidate_model in models:
        try:
            resp = client.models.generate_content(
                model=candidate_model,
                contents=[prompt],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.0,
                ),
            )
            parsed = json.loads(resp.text or "{}")
            indices = parsed.get("approved_indices") if isinstance(parsed, dict) else None
            if isinstance(indices, list):
                valid = sorted({int(i) for i in indices if isinstance(i, int) and 0 <= i < len(candidate_metas)})
                return valid
        except Exception as exc:
            print(f"[MapTransitions] AI route validation failed on {candidate_model}: {exc}")
            continue
    return None


_IN_FLIGHT_LABELS = {
    "airplane",
    "aircraft",
    "airliner",
    "aviation",
    "air travel",
    "wing",
    "airplane wing",
    "airline",
    "flight",
    "aerospace engineering",
    "cloudscape",
    "aerial photography",
}


def _is_in_flight_media(item: Any, feat: Any = None) -> bool:
    """Return True if a media item appears to be shot in-flight / out an airplane window."""
    if item is not None:
        alt = getattr(item, "altitude_m", None)
        if alt is not None:
            try:
                if float(alt) > 1200.0:
                    return True
            except (TypeError, ValueError):
                pass
    if feat is not None:
        for lbl in (getattr(feat, "labels", None) or []):
            low = str(lbl or "").strip().lower()
            if low in _IN_FLIGHT_LABELS or "airplane wing" in low or "air travel" in low:
                return True
    return False


def _compute_destination_center(coords: list[tuple[float, float]]) -> Optional[tuple[float, float]]:
    """Return median (lat, lng) as outlier-resistant destination center when >= 3 points exist."""
    valid = [(float(lat), float(lng)) for lat, lng in coords if lat is not None and lng is not None]
    if len(valid) < 3:
        return None
    lats = sorted(p[0] for p in valid)
    lngs = sorted(p[1] for p in valid)
    mid = len(valid) // 2
    return (lats[mid], lngs[mid])


def _filter_destination_route_points(
    route_points: list[dict[str, Any]],
    max_radius_km: float = 350.0,
    min_gap_km: float = 1.5,
) -> list[dict[str, Any]]:
    """Exclude far-away origin/return outliers and deduplicate repeated return loops within min_gap_km."""
    if not route_points or len(route_points) < 3:
        return list(route_points or [])
    coords = []
    for p in route_points:
        try:
            coords.append((float(p["lat"]), float(p["lng"])))
        except (KeyError, TypeError, ValueError):
            continue
    center = _compute_destination_center(coords)
    if center is None:
        return list(route_points)
    filtered = []
    for p in route_points:
        try:
            lat, lng = float(p["lat"]), float(p["lng"])
        except (KeyError, TypeError, ValueError):
            continue
        if _haversine_km(lat, lng, center[0], center[1]) <= max_radius_km:
            filtered.append(p)
    base = filtered if len(filtered) >= 2 else list(route_points)

    # Deduplicate repeated hotel returns / same-area loops so overview map routes stay clean
    if min_gap_km > 0 and len(base) > 2:
        deduped: list[dict[str, Any]] = []
        for p in base:
            try:
                lat, lng = float(p["lat"]), float(p["lng"])
            except (KeyError, TypeError, ValueError):
                continue
            if any(
                _haversine_km(lat, lng, float(prev["lat"]), float(prev["lng"])) < min_gap_km
                for prev in deduped
            ):
                continue
            deduped.append(p)
        if len(deduped) >= 2:
            return deduped
    return base


def _build_map_transitions(
    edl,
    media_map: dict,
    bounds: Optional[dict[str, float]] = None,
    *,
    min_distance_km: float = 10.0,
    max_distance_km: float = 300.0,
    max_region_radius_km: float = 350.0,
    min_area_clips: int = 1,
    max_transitions: Optional[int] = None,
    duration_sec: float = 2.2,
    target_duration_sec: Optional[float] = None,
    max_transition_ratio: float = 0.15,
    api_key: Optional[str] = None,
    model_chain: Optional[list[str]] = None,
    trip_story_summary: str = "",
    transition_validator_fn: Optional[Callable[[list[dict[str, Any]]], list[int]]] = None,
    features_map: Optional[dict[str, Any]] = None,
) -> list[MapTransition]:
    if len(edl.clips) < 2:
        return []
    teleport_outliers = _detect_teleport_clip_indices(edl.clips, media_map, min_jump_km=min_distance_km)

    region_coords: list[tuple[float, float]] = []
    for i, clip in enumerate(edl.clips):
        if i in teleport_outliers:
            continue
        m_obj = media_map.get(clip.media_id)
        if m_obj and m_obj.lat is not None and m_obj.lng is not None:
            region_coords.append((float(m_obj.lat), float(m_obj.lng)))
    dest_center = _compute_destination_center(region_coords)

    # Build connected-component travel zones (Union-Find) so adjacent stops within same_area_radius_km
    # (e.g. Angel Road <-> Olive Park 7.8km <-> Kankakei 5.1km on Shodoshima) chain into one zone
    # without any trip-specific hardcoding.
    same_area_radius_km = min(8.0, float(min_distance_km) * 0.8)
    n_clips = len(edl.clips)
    clip_area_keys: list[str] = []
    clip_labels: list[str] = []
    clip_coords: list[Optional[tuple[float, float]]] = []
    clip_eligible: list[bool] = []
    for i, clip in enumerate(edl.clips):
        m_obj = media_map.get(clip.media_id)
        lbl = sanitize_location_label(clip.landmark_label or (m_obj.spot_name if m_obj else None)) or ""
        clip_labels.append(lbl)
        clip_area_keys.append((m_obj.cluster_id if m_obj and m_obj.cluster_id else None) or lbl)
        coord: Optional[tuple[float, float]] = None
        if m_obj and m_obj.lat is not None and m_obj.lng is not None:
            coord = (float(m_obj.lat), float(m_obj.lng))
        clip_coords.append(coord)
        is_inf = bool(features_map and m_obj and _is_in_flight_media(m_obj, features_map.get(m_obj.media_id)))
        in_b = bool(coord is not None and (bounds is None or _in_bounds(coord[0], coord[1], bounds)))
        in_reg = bool(
            coord is not None
            and (dest_center is None or _haversine_km(coord[0], coord[1], dest_center[0], dest_center[1]) <= max_region_radius_km)
        )
        clip_eligible.append(i not in teleport_outliers and not is_inf and in_b and in_reg)

    parent = list(range(n_clips))

    def _uf_find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _uf_union(a: int, b: int) -> None:
        ra, rb = _uf_find(a), _uf_find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for i in range(n_clips):
        if not clip_eligible[i]:
            continue
        ak_i = clip_area_keys[i]
        co_i = clip_coords[i]
        for j in range(i + 1, n_clips):
            if not clip_eligible[j]:
                continue
            same_key = bool(ak_i and ak_i == clip_area_keys[j])
            same_radius = bool(
                co_i is not None
                and clip_coords[j] is not None
                and _haversine_km(co_i[0], co_i[1], clip_coords[j][0], clip_coords[j][1]) <= same_area_radius_km
            )
            if same_key or same_radius:
                _uf_union(i, j)

    comp_sizes: dict[int, int] = {}
    comp_labels: dict[int, list[str]] = {}
    for i in range(n_clips):
        if not clip_eligible[i]:
            continue
        r = _uf_find(i)
        comp_sizes[r] = comp_sizes.get(r, 0) + 1
        lbl_i = clip_labels[i]
        if lbl_i:
            lbls = comp_labels.setdefault(r, [])
            if lbl_i not in lbls and len(lbls) < 3:
                lbls.append(lbl_i)

    area_clip_counts: list[int] = [0] * n_clips
    clip_zone_ids: list[str] = [""] * n_clips
    for i in range(n_clips):
        if clip_eligible[i]:
            r = _uf_find(i)
            area_clip_counts[i] = comp_sizes.get(r, 0)
            clip_zone_ids[i] = f"zone_{r}"

    zone_summary_parts = [
        f"{'/'.join(comp_labels.get(r, [f'zone_{r}']))}:{cnt}"
        for r, cnt in sorted(comp_sizes.items(), key=lambda kv: (-kv[1], kv[0]))
    ]

    candidates: list[MapTransition] = []
    candidate_metas: list[dict[str, Any]] = []
    visited_areas: set[str] = set()

    def _is_valid_endpoint(i: int) -> bool:
        return clip_eligible[i] and area_clip_counts[i] >= min_area_clips

    first_valid_idx = next((i for i in range(n_clips) if _is_valid_endpoint(i)), None)
    if first_valid_idx is None:
        print(f"[MapTransitions] min_area_clips={min_area_clips} zones=[{', '.join(zone_summary_parts)}] transitions=[]")
        return []

    first_area = clip_zone_ids[first_valid_idx]
    if first_area:
        visited_areas.add(first_area)

    prev_valid_idx = first_valid_idx
    for curr_idx in range(first_valid_idx + 1, n_clips):
        if not _is_valid_endpoint(curr_idx):
            continue
        c1, c2 = edl.clips[prev_valid_idx], edl.clips[curr_idx]
        m1, m2 = media_map.get(c1.media_id), media_map.get(c2.media_id)
        if not m1 or not m2 or m1.lat is None or m1.lng is None or m2.lat is None or m2.lng is None:
            continue
        from_lbl = clip_labels[prev_valid_idx]
        to_lbl = clip_labels[curr_idx]
        from_area = clip_zone_ids[prev_valid_idx] or (m1.cluster_id or from_lbl)
        to_area = clip_zone_ids[curr_idx] or (m2.cluster_id or to_lbl)
        # Never insert map transition within the same connected zone
        if from_area and to_area and from_area == to_area:
            prev_valid_idx = curr_idx
            continue

        dist = _haversine_km(m1.lat, m1.lng, m2.lat, m2.lng)
        if dist < min_distance_km or dist > max_distance_km:
            prev_valid_idx = curr_idx
            continue

        t1 = _clip_ts_sec(m1)
        t2 = _clip_ts_sec(m2)
        elapsed_min: Optional[float] = None
        if t1 is not None and t2 is not None:
            elapsed_min = round(abs(t2 - t1) / 60.0, 1)
            # Physically impossible short-window teleport (e.g. > 160 km/h over < 30 min)
            if elapsed_min < 30.0 and (dist / max(elapsed_min / 60.0, 1e-6)) > 160.0:
                continue

        is_return_trip = bool(to_area and to_area in visited_areas)
        if is_return_trip:
            # Allow genuine return trips (e.g. A -> B -> C day trip) when timestamps confirm plausible elapsed time (>= 45 min);
            # block un-timestamped revisits by default to avoid unverified ping-pong.
            if elapsed_min is None or elapsed_min < 45.0:
                continue

        if to_area:
            visited_areas.add(to_area)
        candidates.append(
            MapTransition(
                after_clip_index=curr_idx,
                from_lat=float(m1.lat),
                from_lng=float(m1.lng),
                to_lat=float(m2.lat),
                to_lng=float(m2.lng),
                from_label=from_lbl,
                to_label=to_lbl,
                distance_km=round(dist, 1),
                duration_sec=duration_sec,
            )
        )
        candidate_metas.append(
            {
                "index": len(candidates) - 1,
                "from_label": from_lbl,
                "to_label": to_lbl,
                "distance_km": round(dist, 1),
                "from_time": m1.captured_at.isoformat() if m1.captured_at else None,
                "to_time": m2.captured_at.isoformat() if m2.captured_at else None,
                "elapsed_min": elapsed_min,
                "is_return_trip": is_return_trip,
            }
        )
        prev_valid_idx = curr_idx

    # Optional AI / custom validator review when return trips exist or explicit validator is provided
    if candidates and (transition_validator_fn is not None or (api_key and any(m["is_return_trip"] for m in candidate_metas))):
        approved: Optional[list[int]] = None
        if transition_validator_fn is not None:
            approved = transition_validator_fn(candidate_metas)
        else:
            approved = _validate_map_transitions_with_ai(
                candidate_metas,
                api_key=api_key,
                model_chain=model_chain,
                trip_story_summary=trip_story_summary,
            )
        if approved is not None:
            approved_set = set(approved)
            candidates = [t for i, t in enumerate(candidates) if i in approved_set]

    effective_cap = max_transitions
    if target_duration_sec is not None and target_duration_sec > 0 and max_transition_ratio > 0 and duration_sec > 0:
        ratio_cap = int((float(target_duration_sec) * float(max_transition_ratio)) // float(duration_sec))
        if effective_cap is None:
            effective_cap = max(0, ratio_cap)
        else:
            effective_cap = min(effective_cap, max(0, ratio_cap))
    if effective_cap is not None:
        if effective_cap <= 0:
            print(f"[MapTransitions] min_area_clips={min_area_clips} zones=[{', '.join(zone_summary_parts)}] transitions=[] (capped=0)")
            return []
        if len(candidates) > effective_cap:
            candidates.sort(key=lambda t: t.distance_km, reverse=True)
            candidates = candidates[:effective_cap]
    candidates.sort(key=lambda t: t.after_clip_index)
    prior: list[list[float]] = []
    for t in candidates:
        t.previous_segments = [list(seg) for seg in prior]
        prior.append([t.from_lat, t.from_lng, t.to_lat, t.to_lng])
    trans_summary_parts = [
        f"{t.from_label or '?'}->{t.to_label or '?'}({t.distance_km}km@{t.after_clip_index})"
        for t in candidates
    ]
    print(
        f"[MapTransitions] min_area_clips={min_area_clips} "
        f"zones=[{', '.join(zone_summary_parts)}] "
        f"transitions=[{', '.join(trans_summary_parts)}]"
    )
    return candidates


def _select_balanced_candidates_per_day(
    deduped: list[MediaItem],
    pool_size: int,
    precomputed: dict,
) -> list[MediaItem]:
    """
    Round-robin balanced per-day candidate selection before Cloud Vision / DecisionCurator
    so every day of a multi-day trip recap gets fair representation.
    """
    if len(deduped) <= pool_size:
        return list(deduped)
    by_day: dict[str, list[MediaItem]] = {}
    for m in deduped:
        dk = m.captured_at.strftime("%Y-%m-%d") if m.captured_at is not None else "__unknown__"
        by_day.setdefault(dk, []).append(m)

    for dk in by_day:
        by_day[dk].sort(
            key=lambda m: (
                1 if m.award_rank in (1, 2, 3) else 0,
                1 if m.quote_text else 0,
                1 if m.spot_name else 0,
                precomputed.get(m.media_id, ("", 0.0))[1],
            ),
            reverse=True,
        )

    day_keys = sorted(by_day.keys())
    picked: list[MediaItem] = []
    cursor = {dk: 0 for dk in day_keys}
    while len(picked) < pool_size:
        progressed = False
        for dk in day_keys:
            if len(picked) >= pool_size:
                break
            idx = cursor[dk]
            if idx < len(by_day[dk]):
                picked.append(by_day[dk][idx])
                cursor[dk] = idx + 1
                progressed = True
        if not progressed:
            break

    picked.sort(key=lambda m: m.captured_at.timestamp() if m.captured_at else 0.0)
    return picked


def _attach_photos_to_route_points(
    route_points: list[dict[str, Any]],
    media_items: list[MediaItem],
    features_map: dict,
    *,
    max_photo_pins: int = 8,
    max_match_km: float = 2.0,
) -> list[dict[str, Any]]:
    """
    Enrich route_points with representative photo_path thumbnails for journey_map_recap outro.
    Matches each stop by spot_name or nearest GPS (<= max_match_km), preferring highest-scored photos
    and spacing up to max_photo_pins evenly across the itinerary.
    """
    if not route_points or not media_items:
        return [dict(p) for p in route_points]

    enriched = [dict(p) for p in route_points]
    usable_media: list[tuple[float, MediaItem, Path]] = []
    for item in media_items:
        img_p = item.thumbnail_path or (item.file_path if item.media_type == "photo" else None)
        if not img_p or not Path(img_p).is_file():
            continue
        feat = features_map.get(item.media_id)
        if _is_in_flight_media(item, feat):
            continue
        score = float(
            getattr(feat, "decision_score", None)
            or getattr(feat, "overall_score", 0.0)
            or 0.0
        )
        if item.award_rank in (1, 2, 3):
            score += 0.3
        usable_media.append((score, item, Path(img_p)))

    if not usable_media:
        return enriched

    usable_media.sort(key=lambda x: x[0], reverse=True)
    used_media_ids: set[str] = set()
    matched_indices: list[tuple[int, str]] = []

    for idx, pt in enumerate(enriched):
        pt_lat = pt.get("lat")
        pt_lng = pt.get("lng")
        pt_name = str(pt.get("name") or "").strip()
        best_path: Optional[str] = None
        best_mid: Optional[str] = None
        best_rank = (-1, -1.0)

        for score, item, img_p in usable_media:
            if item.media_id in used_media_ids:
                continue
            name_match = bool(pt_name and item.spot_name and (pt_name in item.spot_name or item.spot_name in pt_name))
            dist_km: Optional[float] = None
            if pt_lat is not None and pt_lng is not None and item.lat is not None and item.lng is not None:
                dist_km = _haversine_km(float(pt_lat), float(pt_lng), float(item.lat), float(item.lng))
            if not name_match and (dist_km is None or dist_km > max_match_km):
                continue
            rank = (1 if name_match else 0, score - (dist_km or 0.0) * 0.05)
            if rank > best_rank:
                best_rank = rank
                best_path = str(img_p)
                best_mid = item.media_id

        if best_path and best_mid:
            used_media_ids.add(best_mid)
            matched_indices.append((idx, best_path))

    # Evenly thin to max_photo_pins so start, middle, and end stops stay represented
    if len(matched_indices) > max_photo_pins > 0:
        step = (len(matched_indices) - 1) / max(1, max_photo_pins - 1)
        picked_slots = sorted({int(round(i * step)) for i in range(max_photo_pins)})
        matched_indices = [matched_indices[s] for s in picked_slots]

    for idx, photo_path in matched_indices:
        enriched[idx]["photo_path"] = photo_path
    return enriched


def _select_outro_map_photo_pins(
    candidates: list[MediaItem],
    features_map: dict,
    selected_ids: Optional[set[str]] = None,
    *,
    max_pins: int = 30,
    max_region_radius_km: float = 350.0,
    min_spread_km: float = 0.8,
) -> list[dict[str, Any]]:
    """
    Select high-scoring curated geo-anchored travel photos for the journey_map_recap outro.
    Excludes in-flight photos and far-away origin/return outliers, prefers spatially spread
    distinct spots, and returns pins sorted chronologically by captured_at.
    """
    if not candidates or max_pins <= 0:
        return []

    raw_pool: list[tuple[float, MediaItem, Path]] = []
    coords: list[tuple[float, float]] = []
    for item in candidates:
        if item.lat is None or item.lng is None:
            continue
        img_p = item.thumbnail_path or (item.file_path if item.media_type == "photo" else None)
        if not img_p or not Path(img_p).is_file():
            continue
        feat = features_map.get(item.media_id)
        if _is_in_flight_media(item, feat):
            continue
        score = float(
            getattr(feat, "decision_score", None)
            or getattr(feat, "overall_score", 0.0)
            or 0.0
        )
        if selected_ids and item.media_id in selected_ids:
            score += 0.25
        if item.award_rank in (1, 2, 3):
            score += 0.30
        if item.quote_text:
            score += 0.10
        raw_pool.append((score, item, Path(img_p)))
        coords.append((float(item.lat), float(item.lng)))

    if not raw_pool:
        return []

    center = _compute_destination_center(coords)
    if center is not None:
        in_region = [
            entry for entry in raw_pool
            if _haversine_km(float(entry[1].lat), float(entry[1].lng), center[0], center[1]) <= max_region_radius_km
        ]
        if len(in_region) >= 2:
            raw_pool = in_region

    raw_pool.sort(key=lambda entry: entry[0], reverse=True)

    picked: list[tuple[float, MediaItem, Path]] = []
    picked_ids: set[str] = set()

    # Pass 1: spatially spread distinct locations first
    for entry in raw_pool:
        if len(picked) >= max_pins:
            break
        item = entry[1]
        if any(
            _haversine_km(float(item.lat), float(item.lng), float(p[1].lat), float(p[1].lng)) < min_spread_km
            for p in picked
        ):
            continue
        picked.append(entry)
        picked_ids.add(item.media_id)

    # Pass 2: fill remaining slots avoiding near-identical burst duplicates
    if len(picked) < max_pins:
        for entry in raw_pool:
            if len(picked) >= max_pins:
                break
            item = entry[1]
            if item.media_id in picked_ids:
                continue
            item_ts = item.captured_at.timestamp() if item.captured_at else None
            is_burst = False
            for _s, existing, _p in picked:
                dist_km = _haversine_km(float(item.lat), float(item.lng), float(existing.lat), float(existing.lng))
                if dist_km < 0.05:
                    ex_ts = existing.captured_at.timestamp() if existing.captured_at else None
                    if item_ts is None or ex_ts is None or abs(item_ts - ex_ts) < 120.0:
                        is_burst = True
                        break
            if is_burst:
                continue
            picked.append(entry)
            picked_ids.add(item.media_id)

    picked.sort(key=lambda entry: entry[1].captured_at.timestamp() if entry[1].captured_at else 0.0)
    return [
        {
            "name": str(item.spot_name or "")[:16],
            "lat": float(item.lat),
            "lng": float(item.lng),
            "photo_path": str(img_p),
        }
        for _score, item, img_p in picked
    ]


def _select_outro_wall_items(
    deduped: list[MediaItem],
    junk_items: list[MediaItem],
    selected_ids: set[str],
    last_media_id: Optional[str] = None,
) -> list[MediaItem]:
    """
    Build photo-wall outro candidates from all deduplicated non-junk media
    (including unselected photos!), prioritizing unselected gems first so they
    reveal immediately around the final clip during zoom-out.
    """
    junk_ids = {m.media_id for m in (junk_items or [])}
    unselected: list[MediaItem] = []
    selected_others: list[MediaItem] = []
    for item in deduped or []:
        if item.media_id in junk_ids:
            continue
        if last_media_id and item.media_id == last_media_id:
            continue
        img_candidate = item.thumbnail_path or item.file_path
        if not img_candidate or not Path(img_candidate).is_file():
            continue
        if item.media_id in selected_ids:
            selected_others.append(item)
        else:
            unselected.append(item)
    return unselected + selected_others


def _load_menus_file(menus_path: Optional[Path]) -> list[MenuHighlightEntry]:
    if not menus_path or not menus_path.is_file():
        return []
    try:
        raw = json.loads(menus_path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            return []
        return [MenuHighlightEntry(**item) for item in raw if isinstance(item, dict)]
    except Exception:
        return []


def run_pipeline(
    config: PipelineConfig,
    media_source: Optional[MediaSource] = None,
    decision_curator: Optional[DecisionCurator] = None,
    video_selector: Optional[VideoSegmentSelector] = None,
) -> PipelineReport:
    """Execute the full 5-stage automated highlight video editing pipeline."""
    config.resolve_credentials()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    config.workspace_tmp_dir.mkdir(parents=True, exist_ok=True)
    run_tmp_dir = config.workspace_tmp_dir / f"run_{uuid.uuid4().hex[:8]}"
    run_tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Stage 1: Load and normalize media
        source = media_source or LocalFolderSource(config.input_dir)
        raw_items = source.load_media(run_tmp_dir)
        if not raw_items:
            if config.target_duration_sec is None:
                return _write_deferred_report(
                    config,
                    defer_reason=f"No media found in {config.input_dir} (0 < {config.min_assets_30s}); deferred to next trigger.",
                    total_raw_media=0,
                    deduplicated_candidates=0,
                )
            raise RuntimeError(f"No supported photos or videos found in: {config.input_dir}")

        # Stage 2a: Pre-filter deduplication & blur removal
        deduped, precomputed = deduplicate_and_filter(raw_items, min_keep=min(3, len(raw_items)))

        # Resolve initial target duration (unified days * 18s ±20% or explicit) & early defer check
        is_auto_duration = config.target_duration_sec is None
        target_duration = config.target_duration_sec
        if config.trip_days is not None and int(config.trip_days) >= 1:
            effective_days = int(config.trip_days)
        else:
            distinct_dates = {
                m.captured_at.date().isoformat()
                for m in deduped
                if getattr(m, "captured_at", None) is not None
            }
            effective_days = max(1, len(distinct_dates))
        dyn_desired_sec, dyn_min_sec, dyn_max_sec = resolve_day_scaled_duration_bounds(
            days=effective_days,
            available_count=len(deduped),
            seconds_per_day=config.seconds_per_day,
            variance_ratio=config.duration_variance_ratio,
            baseline_assets_per_day=config.baseline_assets_per_day,
        )
        if is_auto_duration:
            if len(deduped) < config.min_assets_30s:
                return _write_deferred_report(
                    config,
                    defer_reason=(
                        f"Insufficient deduplicated assets ({len(deduped)} < {config.min_assets_30s}); "
                        "deferred to next trigger."
                    ),
                    total_raw_media=len(raw_items),
                    deduplicated_candidates=len(deduped),
                )
            duration_plan = plan_duration(
                target_duration_sec=dyn_desired_sec,
                available_count=len(deduped),
                pace=config.pace,
            )
            target_duration = duration_plan.target_duration_sec
        else:
            duration_plan = plan_duration(
                target_duration_sec=target_duration,
                available_count=len(deduped),
                pace=config.pace,
            )

        # Load optional spots.json, quotes.json, and menus.json
        spots_path = config.spots_file or (config.input_dir / "spots.json")
        quotes_path = config.quotes_file or (config.input_dir / "quotes.json")
        menus_path = config.menus_file or (config.input_dir / "menus.json")
        spots = load_spots_file(spots_path)
        quotes = load_quotes_file(quotes_path)
        menus = _load_menus_file(menus_path)

        # Pre-attach quotes & geo clusters before pool pruning so quote/spot-rich items stay in pool
        pre_features: dict = {}
        pre_clusters = cluster_media_by_location(
            deduped,
            pre_features,
            spots=spots,
            radius_m=config.cluster_radius_m,
            enable_geocode=False,
        )
        pre_quotes_matched = attach_quotes_to_media(deduped, pre_features, quotes)

        # Keep top candidate_pool_size items prioritizing balanced per-day coverage (for trip_recap) or global score
        if len(deduped) > duration_plan.candidate_pool_size:
            if config.balance_per_day:
                candidates = _select_balanced_candidates_per_day(
                    deduped, duration_plan.candidate_pool_size, precomputed
                )
            else:
                deduped_sorted = sorted(
                    deduped,
                    key=lambda m: (
                        1 if m.quote_text else 0,
                        1 if m.spot_name else 0,
                        precomputed.get(m.media_id, ("", 0.0))[1],
                    ),
                    reverse=True,
                )
                candidates = deduped_sorted[: duration_plan.candidate_pool_size]
                candidates.sort(key=lambda m: m.captured_at.timestamp() if m.captured_at else 0.0)
        else:
            candidates = deduped

        # Stage 2b: Visual feature extraction
        if config.vision_backend == "gcp":
            analyzer = GCPVisionAnalyzer(credentials_path=config.google_application_credentials)
        else:
            analyzer = LocalVisionAnalyzer()
        features_map = analyzer.analyze(candidates, precomputed)

        # Stage 2.5: Finalize geo clusters (with Vision landmarks + optional Nominatim) and quote score boosts
        geo_clusters = cluster_media_by_location(
            candidates,
            features_map,
            spots=spots,
            radius_m=config.cluster_radius_m,
            enable_geocode=config.enable_geocode,
            cache_path=config.workspace_tmp_dir / "geocode_cache.json",
        )
        enforce_traditional_chinese_labels(
            items=candidates,
            clusters=geo_clusters,
            features=features_map,
            api_key=config.gemini_api_key,
            model_chain=[config.gemini_model] if config.gemini_model else None,
        )
        apply_quote_score_boost(candidates, features_map)

        # Stage 2c: gemini-decision-2 per-photo curation, junk elimination & ratio recommendation
        decision_used = False
        junk_items: list[MediaItem] = []
        junk_filtered_count = 0
        recommended_scenic_ratio: Optional[float] = None
        curator: Optional[DecisionCurator] = decision_curator
        decision_api_key = config.gemini_api_key_free or config.gemini_api_key
        decision_fallback_key = config.gemini_api_key if (config.gemini_api_key_free and config.gemini_api_key and config.gemini_api_key_free != config.gemini_api_key) else None
        if curator is None and config.enable_decision_curation and decision_api_key:
            curator = DecisionCurator(
                api_key=decision_api_key,
                fallback_api_key=decision_fallback_key,
                memorable_threshold=config.decision_memorable_threshold,
                concurrency=config.decision_concurrency,
            )

        if curator is not None and config.enable_decision_curation:
            decision_used = True
            kept_candidates, junk_items = curator.curate(candidates, features_map)
            junk_filtered_count = len(junk_items)
            if is_auto_duration:
                if len(kept_candidates) < config.min_assets_30s:
                    return _write_deferred_report(
                        config,
                        defer_reason=(
                            f"Insufficient curated travel assets ({len(kept_candidates)} < {config.min_assets_30s} "
                            f"after filtering {junk_filtered_count} non-memorable assets); deferred to next trigger."
                        ),
                        total_raw_media=len(raw_items),
                        deduplicated_candidates=len(deduped),
                        decision_curation_enabled=True,
                        decision_junk_filtered_count=junk_filtered_count,
                    )
                candidates = kept_candidates
            else:
                if kept_candidates:
                    candidates = kept_candidates
                else:
                    candidates = sorted(
                        candidates,
                        key=lambda m: (
                            features_map[m.media_id].memorable_prob
                            if m.media_id in features_map and features_map[m.media_id].memorable_prob is not None
                            else 0.0
                        ),
                        reverse=True,
                    )[: min(3, len(candidates))]
                    candidates.sort(key=lambda m: m.captured_at.timestamp() if m.captured_at else 0.0)
                duration_plan = plan_duration(
                    target_duration_sec=target_duration,
                    available_count=len(candidates),
                    pace=config.pace,
                )

            if config.scenic_ratio is None:
                recommended_scenic_ratio = curator.recommend_scenic_ratio(candidates, features_map)

        # Stage 2d: Full-video highlight segment selection (3-6s, or full original if <3s)
        selector: Optional[VideoSegmentSelector] = video_selector
        if selector is None and config.enable_video_segment_selector and config.gemini_api_key:
            selector = VideoSegmentSelector(
                api_key=config.gemini_api_key,
                model_name=config.gemini_model,
                retry_delay_sec=config.gemini_retry_delay_sec,
            )
        if selector is not None and config.enable_video_segment_selector:
            selector.analyze_videos(candidates, features_map, run_tmp_dir)

        if is_auto_duration:
            dyn_desired_sec, dyn_min_sec, dyn_max_sec = resolve_day_scaled_duration_bounds(
                days=effective_days,
                available_count=len(candidates),
                seconds_per_day=config.seconds_per_day,
                variance_ratio=config.duration_variance_ratio,
                baseline_assets_per_day=config.baseline_assets_per_day,
            )
            dyn_plan = plan_dynamic_duration(
                candidates=candidates,
                features=features_map,
                pace=config.pace,
                min_assets=config.min_assets_30s,
                min_duration_sec=dyn_min_sec,
                max_duration_sec=dyn_max_sec,
                target_hint_sec=dyn_desired_sec,
            )
            if dyn_plan is None:
                return _write_deferred_report(
                    config,
                    defer_reason=(
                        f"Insufficient curated travel assets ({len(candidates)} < {config.min_assets_30s}); "
                        "deferred to next trigger."
                    ),
                    total_raw_media=len(raw_items),
                    deduplicated_candidates=len(deduped),
                    decision_curation_enabled=decision_used,
                    decision_junk_filtered_count=junk_filtered_count,
                )
            duration_plan = dyn_plan
            target_duration = dyn_plan.target_duration_sec

        effective_scenic_ratio = (
            config.scenic_ratio if config.scenic_ratio is not None else recommended_scenic_ratio
        )
        scenic_ratio_is_recommendation = (
            config.scenic_ratio is None and recommended_scenic_ratio is not None
        )

        # Stage 3: AI Director EDL generation
        music_library = load_music_library(config.music_dir)
        if config.director_backend == "gemini":
            director = GeminiDirector(
                api_key=config.gemini_api_key or "",
                model_name=config.gemini_model,
                retry_delay_sec=config.gemini_retry_delay_sec,
            )
        else:
            director = LocalHeuristicDirector()

        edl = director.direct(
            candidates=candidates,
            features=features_map,
            music_library=music_library,
            duration_plan=duration_plan,
            title=config.title,
            subtitle=config.subtitle,
            scenic_ratio=effective_scenic_ratio,
            scenic_ratio_is_recommendation=scenic_ratio_is_recommendation,
            geo_clusters=geo_clusters,
            enable_captions=config.enable_captions,
            quotes=quotes,
            menus=menus,
            trip_story_summary=config.trip_story_summary,
            past_titles=config.past_titles,
            used_music_ids=config.used_music_ids,
        )

        # Populate map transitions (>= 10 km between distinct area chapters, capped at <= 15% of total video duration)
        media_map = {m.media_id: m for m in candidates}
        map_bounds = config.handdrawn_map_bounds if config.map_tile_source == "handdrawn" else None
        edl.map_transitions = _build_map_transitions(
            edl,
            media_map,
            map_bounds,
            min_distance_km=10.0,
            min_area_clips=max(1, int(config.min_map_area_clips)),
            max_transitions=None,
            duration_sec=PACE_MAP_TRANSITION_SECONDS.get(config.pace, 2.2),
            target_duration_sec=target_duration,
            max_transition_ratio=0.15,
            api_key=config.gemini_api_key,
            model_chain=[config.gemini_model] if config.gemini_model else None,
            trip_story_summary=config.trip_story_summary,
            features_map=features_map,
        )
        maps_total = sum(float(m.duration_sec or 0.0) for m in edl.map_transitions)
        if is_auto_duration:
            natural_total = sum(c.duration_sec for c in edl.clips) + maps_total
            target_duration = round(
                min(dyn_max_sec, max(dyn_min_sec, natural_total)),
                2,
            )
            edl.target_duration_sec = target_duration
            if natural_total < config.min_dynamic_duration_sec or natural_total > config.max_dynamic_duration_sec:
                clips_budget = max(len(edl.clips) * 1.0, target_duration - maps_total)
                rescale_clips_protecting_videos(edl.clips, media_map, clips_budget)
        elif edl.map_transitions:
            # Fixed explicit target_duration_sec: rescale photo durations first to protect videos
            clips_budget = max(len(edl.clips) * 1.0, edl.target_duration_sec - maps_total)
            rescale_clips_protecting_videos(edl.clips, media_map, clips_budget)

        # Stage 4: Audio climax & beat snapping
        audio_plan: Optional[AudioPlan] = None
        selected_track = next((m for m in music_library if m.music_id == edl.music_id), None)
        music_credit = format_music_credit(selected_track)
        if selected_track and selected_track.file_path and selected_track.file_path.exists():
            audio_plan = analyze_audio_and_snap_edl(
                edl, selected_track.file_path, music_credit=music_credit, media_map=media_map
            )

        # Stage 5: Render 1080x1920 highlight video
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        video_path = config.output_dir / f"Highlight_{timestamp}.mp4"
        edl_path = config.output_dir / f"edl_{timestamp}.json"
        report_path = config.output_dir / f"report_{timestamp}.json"

        selected_ids = {c.media_id for c in edl.clips}
        last_media_id = edl.clips[-1].media_id if edl.clips else None
        outro_wall_items = _select_outro_wall_items(
            deduped=deduped,
            junk_items=junk_items,
            selected_ids=selected_ids,
            last_media_id=last_media_id,
        )
        effective_route_points = list(config.outro_route_points or [])
        if len(effective_route_points) < 2:
            # Fallback to chronological geo-anchored media points if itinerary routePoints not provided
            for m_item in sorted(candidates, key=lambda x: x.captured_at.timestamp() if x.captured_at else 0.0):
                if m_item.lat is None or m_item.lng is None:
                    continue
                if effective_route_points and abs(effective_route_points[-1]["lat"] - m_item.lat) < 0.001 and abs(effective_route_points[-1]["lng"] - m_item.lng) < 0.001:
                    continue
                effective_route_points.append({
                    "name": str(m_item.spot_name or "")[:16],
                    "lat": float(m_item.lat),
                    "lng": float(m_item.lng),
                })
        effective_route_points = _filter_destination_route_points(effective_route_points)

        is_recap_mode = config.highlight_mode == "trip_recap"
        curated_outro_pins = (
            _select_outro_map_photo_pins(
                candidates,
                features_map,
                selected_ids=selected_ids,
                max_pins=30,
            )
            if is_recap_mode
            else []
        )

        outro_style_used = select_outro_style(
            requested_style=config.outro_style,
            used_styles=config.used_outro_styles,
            has_map_route=(len(curated_outro_pins) >= 2 or len(effective_route_points) >= 2),
            allow_journey_map=is_recap_mode,
        )

        # Prefer curated geo-anchored photo pins for journey_map_recap; fallback to itinerary route points
        if outro_style_used == "journey_map_recap":
            if len(curated_outro_pins) >= 2:
                effective_route_points = curated_outro_pins
            elif effective_route_points:
                effective_route_points = _attach_photos_to_route_points(
                    effective_route_points,
                    candidates,
                    features_map,
                    max_photo_pins=30,
                )

        # Final safeguard: guarantee all rendered landmarks, map transitions & outro route names are Traditional Chinese
        translated_map = enforce_traditional_chinese_labels(
            edl=edl,
            outro_route_points=effective_route_points,
            api_key=config.gemini_api_key,
            model_chain=[config.gemini_model] if config.gemini_model else None,
        )
        if translated_map:
            edl.title = format_highlight_title(
                edl.clips,
                media_map,
                fallback_title=edl.title,
                date_label=edl.subtitle,
            )

        actual_duration = render_highlight_video(
            edl=edl,
            media_map=media_map,
            features_map=features_map,
            audio_plan=audio_plan,
            output_path=video_path,
            target_w=config.width,
            target_h=config.height,
            fps=config.fps,
            font_path=config.font_path,
            theme_primary_color=config.theme_primary_color,
            theme_bg_color=config.theme_bg_color,
            handdrawn_map_path=config.handdrawn_map_path,
            handdrawn_map_bounds=config.handdrawn_map_bounds,
            map_tile_source=config.map_tile_source,
            map_tile_cache_dir=config.workspace_tmp_dir / "map_tiles",
            outro_wall_items=outro_wall_items,
            outro_wall_duration_sec=(min(float(config.outro_duration_sec), 3.5) if float(target_duration or 0.0) <= 25.0 else config.outro_duration_sec),
            outro_style=outro_style_used,
            outro_route_points=effective_route_points,
        )

        edl_path.write_text(edl.model_dump_json(indent=2), encoding="utf-8")

        featured_landmarks = sorted(
            {c.landmark_label for c in edl.clips if c.landmark_label}
        )
        selected_storage_paths = [
            media_map[c.media_id].storage_path
            for c in edl.clips
            if c.media_id in media_map and media_map[c.media_id].storage_path
        ]
        report = PipelineReport(
            status="rendered",
            output_video_path=video_path.resolve(),
            edl_path=edl_path.resolve(),
            target_duration_sec=target_duration,
            actual_duration_sec=round(actual_duration, 3),
            total_raw_media=len(raw_items),
            deduplicated_candidates=len(deduped),
            required_min_assets=config.min_assets_30s,
            selected_clip_count=len(edl.clips),
            music_id=selected_track.music_id if selected_track else "",
            music_used=selected_track.title if selected_track else "none",
            music_artist=selected_track.artist if selected_track else "",
            music_license_note=selected_track.license_note if selected_track else "",
            music_credit=music_credit,
            bgm_start_sec=audio_plan.bgm_start_sec if audio_plan else 0.0,
            vision_backend=config.vision_backend,
            director_backend=config.director_backend,
            director_model_used=getattr(director, "last_model_used", config.gemini_model),
            scenic_ratio_requested=config.scenic_ratio,
            scenic_ratio_recommended=recommended_scenic_ratio,
            decision_curation_enabled=decision_used,
            decision_junk_filtered_count=junk_filtered_count,
            geo_clusters_count=len(geo_clusters) if geo_clusters else len(pre_clusters),
            quotes_matched_count=sum(1 for m in candidates if m.quote_text) or pre_quotes_matched,
            featured_landmarks=featured_landmarks,
            title=edl.title or config.title,
            subtitle=edl.subtitle or config.subtitle,
            outro_style_used=outro_style_used,
            updated_story_summary=edl.updated_story_summary,
            story_cards_count=len(edl.story_cards),
            selected_storage_paths=selected_storage_paths,
        )
        report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        return report
    finally:
        shutil.rmtree(run_tmp_dir, ignore_errors=True)
