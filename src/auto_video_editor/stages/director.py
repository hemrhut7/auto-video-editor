from __future__ import annotations

import json
import random
import re
import time
from abc import ABC, abstractmethod
from datetime import date
from itertools import zip_longest
from pathlib import Path
from typing import Optional

from ..config import DEFAULT_GEMINI_FALLBACK_CHAIN
from ..models import (
    DurationPlan,
    EDLClip,
    EditDecisionList,
    GeoCluster,
    MediaItem,
    MenuHighlightEntry,
    MotionType,
    MusicTrack,
    NarrativeRole,
    QuoteEntry,
    StoryCard,
    VisionFeatures,
)
from .geo_context import (
    is_generic_shop_or_category_label,
    needs_traditional_chinese_translation,
    sanitize_location_label,
)
from .video_selector import (
    DEFAULT_STATIC_SCENERY_MAX_SEC,
    DEFAULT_VIDEO_MAX_SEC,
    clamp_video_segment,
    compute_fallback_video_segment,
    is_retryable_gemini_error,
)


def _filter_and_shuffle_music(
    music_library: list[MusicTrack],
    used_music_ids: Optional[list[str]] = None,
    *,
    shuffle: bool = True,
) -> list[MusicTrack]:
    """Exclude recently used BGM tracks (matching music_id or title) and optionally shuffle order."""
    if not music_library:
        return []
    used_clean = [str(x).strip().lower() for x in (used_music_ids or []) if str(x).strip()]
    pool = list(music_library)
    if used_clean:
        used_set = set(used_clean)
        fresh = [
            m for m in pool
            if m.music_id.strip().lower() not in used_set and m.title.strip().lower() not in used_set
        ]
        if len(fresh) >= min(3, len(pool)):
            pool = fresh
        else:
            recent_set = set(used_clean[-3:])
            recent_fresh = [
                m for m in pool
                if m.music_id.strip().lower() not in recent_set and m.title.strip().lower() not in recent_set
            ]
            if recent_fresh:
                pool = recent_fresh
    if shuffle and len(pool) > 1:
        random.Random().shuffle(pool)
    return pool

_ANON_CREDIT_NAMES = {"無名", "匿名", "anonymous", "anon"}
_IMAGE_MIME_BY_EXT = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}


def load_music_library(music_dir: Path) -> list[MusicTrack]:
    """Load music_library.json and resolve absolute MP3 paths safely inside music_dir."""
    lib_file = music_dir / "music_library.json"
    if not lib_file.exists():
        return []
    resolved_root = music_dir.resolve()
    raw = json.loads(lib_file.read_text(encoding="utf-8"))
    tracks: list[MusicTrack] = []
    for entry in raw:
        track = MusicTrack(**entry)
        candidate_path = (resolved_root / track.filename).resolve()
        if candidate_path.is_relative_to(resolved_root) and candidate_path.is_file():
            track.file_path = candidate_path
            tracks.append(track)
    return tracks


def _strip_anonymous_attribution(caption: str, uploader: str) -> str:
    """Ensure anonymous quote captions never leak author attribution."""
    cleaned = re.sub(r"\s*[—–-]\s*[^—–-]+$", "", caption).strip()
    if uploader and uploader != "Traveler" and uploader in cleaned:
        cleaned = cleaned.replace(uploader, "").strip()
    return cleaned


def _filter_credits(raw_credits: list[str]) -> list[str]:
    out = []
    seen = set()
    for name in raw_credits:
        n = str(name or "").strip()
        if not n or n.lower() in _ANON_CREDIT_NAMES:
            continue
        if n not in seen:
            seen.add(n)
            out.append(n)
    return sorted(out)


def _format_concise_caption(item: MediaItem, max_len: int = 18) -> Optional[str]:
    """Create a concise caption from an attached quote while respecting anonymity."""
    if not item.quote_text:
        return None
    text = " ".join(item.quote_text.split())
    if len(text) > max_len:
        text = text[: max_len - 1] + "…"
    if not item.is_anonymous_quote and item.quote_speaker and len(text) + len(item.quote_speaker) + 3 <= max_len + 4:
        return f"「{text}」— {item.quote_speaker}"
    return f"「{text}」"


def format_date_range_label(dates: list[date]) -> str:
    """Format sorted/unique dates as YYYY.MM.DD, YYYY.MM.DD-DD, YYYY.MM.DD-MM.DD, or YYYY.MM.DD-YYYY.MM.DD."""
    unique = sorted(set(dates))
    if not unique:
        return ""
    start, end = unique[0], unique[-1]
    if start == end:
        return start.strftime("%Y.%m.%d")
    if start.year == end.year and start.month == end.month:
        return f"{start.strftime('%Y.%m.%d')}-{end.strftime('%d')}"
    if start.year == end.year:
        return f"{start.strftime('%Y.%m.%d')}-{end.strftime('%m.%d')}"
    return f"{start.strftime('%Y.%m.%d')}-{end.strftime('%Y.%m.%d')}"


def format_highlight_title(
    clips: list[EDLClip],
    media_map: dict[str, MediaItem],
    fallback_title: str = "",
    *,
    date_label: str = "",
    max_places: int = 5,
) -> str:
    """Build deterministic clean highlight title: '<date_label> <place1>．<place2>．...'."""
    places: list[str] = []
    for clip in clips:
        item = media_map.get(clip.media_id)
        lbl = (
            (sanitize_location_label(item.spot_name) if item else None)
            or sanitize_location_label(clip.landmark_label)
        )
        if lbl and lbl not in places:
            places.append(lbl)
            if len(places) >= max_places:
                break

    clean_date = str(date_label or "").strip()
    places_part = "．".join(places)
    if clean_date and places_part:
        return f"{clean_date} {places_part}"
    if places_part:
        return places_part
    fb = str(fallback_title or "").strip()
    if clean_date and fb and not fb.startswith(clean_date):
        return f"{clean_date} {fb}"
    return clean_date or fb


_PLACEHOLDER_TITLES = {"旅遊精華", "旅程精華", "travel highlight", "daily highlight", "highlight"}


def _is_valid_thematic_title(raw_title: Optional[str]) -> bool:
    """Return True if an AI-generated cover title is clean, thematic, and free of shop/category dumps."""
    text = str(raw_title or "").strip()
    if not text or len(text) < 2 or len(text) > 24:
        return False
    if text.lower() in _PLACEHOLDER_TITLES:
        return False
    if is_generic_shop_or_category_label(text):
        return False
    return True


def _order_clips_by_area_chapters(
    clips: list[EDLClip],
    media_map: dict[str, MediaItem],
) -> list[EDLClip]:
    """
    Preserve true chronological order (`captured_at`) so real A -> B -> C day-trip return routes
    are never scrambled. Clips missing `captured_at` are anchored right after the last timestamped
    clip of their matching geographic area (if any) so they stay in context.
    """
    if len(clips) <= 1:
        return list(clips)

    def _area_key(clip: EDLClip) -> str:
        item = media_map.get(clip.media_id)
        return (
            (item.cluster_id if item and item.cluster_id else None)
            or (sanitize_location_label(item.spot_name) if item else None)
            or sanitize_location_label(clip.landmark_label)
            or "__nogps__"
        )

    def _ts(clip: EDLClip) -> Optional[float]:
        item = media_map.get(clip.media_id)
        if item is None or item.captured_at is None:
            return None
        dt = item.captured_at
        if dt.tzinfo is not None:
            return dt.replace(tzinfo=None).timestamp()
        return dt.timestamp()

    timed: list[tuple[float, int, EDLClip]] = []
    untimed: list[tuple[int, EDLClip]] = []
    for idx, clip in enumerate(clips):
        ts = _ts(clip)
        if ts is not None:
            timed.append((ts, idx, clip))
        else:
            untimed.append((idx, clip))

    timed.sort(key=lambda pair: (pair[0], pair[1]))
    ordered: list[EDLClip] = [pair[2] for pair in timed]

    # Insert untimed clips right after the last clip sharing the same area_key
    for _, clip in untimed:
        ak = _area_key(clip)
        insert_pos = len(ordered)
        if ak != "__nogps__":
            for pos in range(len(ordered) - 1, -1, -1):
                if _area_key(ordered[pos]) == ak:
                    insert_pos = pos + 1
                    break
        ordered.insert(insert_pos, clip)
    return ordered


def format_highlight_date_subtitle(
    clips: list[EDLClip],
    media_map: dict[str, MediaItem],
    fallback_subtitle: str = "",
) -> str:
    """Build deterministic date/range subtitle from clip timestamps or fallback date strings."""
    dates: list[date] = []
    for clip in clips:
        item = media_map.get(clip.media_id)
        if item and item.captured_at is not None:
            dates.append(item.captured_at.date())
    if dates:
        return format_date_range_label(dates)

    raw_fb = str(fallback_subtitle or "").strip()
    if raw_fb:
        parsed_dates: list[date] = []
        for match in re.findall(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", raw_fb):
            try:
                parsed_dates.append(date(int(match[0]), int(match[1]), int(match[2])))
            except ValueError:
                continue
        if parsed_dates:
            return format_date_range_label(parsed_dates)
    return raw_fb


def rescale_clips_protecting_videos(
    clips: list[EDLClip],
    media_map: dict[str, MediaItem],
    clips_budget: float,
) -> None:
    """Scale photo durations first so videos retain their curated 3-6s (or <3s full) lengths."""
    if not clips or clips_budget <= 0:
        return
    video_clips = [c for c in clips if c.media_type == "video"]
    photo_clips = [c for c in clips if c.media_type != "video"]
    video_total = sum(c.duration_sec for c in video_clips)
    if photo_clips and clips_budget - video_total >= len(photo_clips) * 1.0:
        photo_total = sum(c.duration_sec for c in photo_clips)
        if photo_total > 0:
            p_scale = (clips_budget - video_total) / photo_total
            for c in photo_clips:
                c.duration_sec = round(max(1.0, min(6.0, c.duration_sec * p_scale)), 3)
        return

    total = sum(c.duration_sec for c in clips)
    if total <= 0:
        return
    scale = clips_budget / total
    for c in clips:
        if c.media_type == "video":
            item = media_map.get(c.media_id)
            if item and item.duration_sec > 0:
                if item.duration_sec <= 3.0:
                    c.start_sec = 0.0
                    c.end_sec = round(max(0.1, item.duration_sec), 3)
                    c.duration_sec = c.end_sec
                else:
                    scaled_dur = max(3.0, min(6.0, c.duration_sec * scale))
                    c.end_sec = round(min(item.duration_sec, c.start_sec + scaled_dur), 3)
                    c.duration_sec = round(max(0.1, c.end_sec - c.start_sec), 3)
        else:
            c.duration_sec = round(max(1.0, c.duration_sec * scale), 3)


def _sanitize_edl(
    edl: EditDecisionList,
    media_map: dict[str, MediaItem],
    features_map: dict[str, VisionFeatures],
    music_library: list[MusicTrack],
    duration_plan: DurationPlan,
    enable_captions: bool = True,
    quotes: Optional[list[QuoteEntry]] = None,
    menus: Optional[list[MenuHighlightEntry]] = None,
    fallback_subtitle: str = "",
) -> EditDecisionList:
    """Validate and normalize EDL clips against actual media items and target duration."""
    valid_music_ids = {m.music_id for m in music_library}
    if edl.music_id not in valid_music_ids and music_library:
        edl.music_id = music_library[0].music_id

    sanitized_clips: list[EDLClip] = []
    seen_ids: set[str] = set()
    for clip in edl.clips:
        item = media_map.get(clip.media_id)
        if item is None or clip.media_id in seen_ids:
            continue
        seen_ids.add(clip.media_id)
        clip.media_type = item.media_type
        if item.media_type == "video":
            feat_v = features_map.get(item.media_id)
            max_v_cap = DEFAULT_STATIC_SCENERY_MAX_SEC if (feat_v and feat_v.video_is_static_scenery) else DEFAULT_VIDEO_MAX_SEC
            raw_end = (
                clip.end_sec
                if clip.end_sec > clip.start_sec
                else clip.start_sec + clip.duration_sec
            )
            start, end = clamp_video_segment(clip.start_sec, raw_end, item.duration_sec, max_sec=max_v_cap)
            clip.start_sec = start
            clip.end_sec = end
            clip.duration_sec = round(max(0.1, end - start), 3)
        else:
            clip.start_sec = 0.0
            clip.end_sec = 0.0
            clip.duration_sec = round(max(1.0, min(clip.duration_sec, 6.0)), 3)

        # Strictly prefer verified Traditional Chinese area / major itinerary spot name;
        # if spot_name is still non-Traditional-Chinese (e.g. English/kana) and AI provided clean Traditional Chinese, prefer AI label.
        verified_area = sanitize_location_label(item.spot_name)
        ai_label = sanitize_location_label(clip.landmark_label)
        if verified_area and not needs_traditional_chinese_translation(verified_area):
            clip.landmark_label = verified_area
        elif ai_label and not needs_traditional_chinese_translation(ai_label):
            clip.landmark_label = ai_label
        else:
            clip.landmark_label = verified_area or ai_label

        clip.award_badge = None

        if not enable_captions:
            clip.caption_text = None
        else:
            raw_cap = clip.caption_text or (item.quote_text if item.quote_text else None)
            if raw_cap:
                cap = " ".join(str(raw_cap).split())
                cap = _strip_anonymous_attribution(cap, item.uploader)
                if item.quote_speaker and item.quote_speaker in cap:
                    cap = cap.replace(item.quote_speaker, "").strip(" —–-:")
                if len(cap) > 60:
                    cap = cap[:59] + "…"
                clip.caption_text = cap or None
            else:
                clip.caption_text = None

        sanitized_clips.append(clip)

    if not sanitized_clips:
        # Fallback if model returned no valid media_ids
        fallback_items = list(media_map.values())[: duration_plan.target_clip_count]
        for idx, item in enumerate(fallback_items):
            if item.media_type == "video":
                feat = features_map.get(item.media_id)
                if (
                    feat is not None
                    and feat.recommended_start_sec is not None
                    and feat.recommended_end_sec is not None
                ):
                    v_start, v_end = clamp_video_segment(
                        feat.recommended_start_sec,
                        feat.recommended_end_sec,
                        item.duration_sec,
                    )
                else:
                    v_start, v_end = compute_fallback_video_segment(item.duration_sec)
                clip_dur = round(max(0.1, v_end - v_start), 3)
            else:
                v_start, v_end = 0.0, 0.0
                clip_dur = duration_plan.avg_clip_sec
            sanitized_clips.append(
                EDLClip(
                    media_id=item.media_id,
                    media_type=item.media_type,
                    start_sec=v_start,
                    end_sec=v_end,
                    duration_sec=clip_dur,
                    motion="zoom_in" if idx % 2 == 0 else "zoom_out",
                    landmark_label=item.spot_name,
                    caption_text=_format_concise_caption(item) if enable_captions else None,
                )
            )

    # Group same-area clips into contiguous chapters ordered chronologically (no route ping-pong)
    sanitized_clips = _order_clips_by_area_chapters(sanitized_clips, media_map)
    n_clips = len(sanitized_clips)
    for idx, c in enumerate(sanitized_clips):
        if idx == 0:
            c.narrative_role = "intro"
        elif idx == n_clips - 1:
            c.narrative_role = "outro"
        elif idx >= n_clips // 2:
            c.narrative_role = "climax"
        else:
            c.narrative_role = "build"

    # Standalone story cards (quote wall and menu cards) are disabled.
    edl.story_cards = []
    edl.subtitle = format_highlight_date_subtitle(
        sanitized_clips,
        media_map,
        fallback_subtitle=fallback_subtitle or edl.subtitle,
    )
    raw_ai_title = str(edl.title or "").strip()
    fallback_title = raw_ai_title if _is_valid_thematic_title(raw_ai_title) else ""
    edl.title = format_highlight_title(
        sanitized_clips,
        media_map,
        fallback_title=fallback_title,
        date_label=edl.subtitle,
    )
    edl.updated_story_summary = str(edl.updated_story_summary or "").strip()[:800]

    # Rescale photo durations first so videos keep their curated 3-6s (or <3s full) lengths
    maps_total = sum(float(mt.duration_sec or 1.8) for mt in (edl.map_transitions or []))
    target = duration_plan.target_duration_sec
    clips_budget = max(len(sanitized_clips) * 1.0, target - maps_total)
    rescale_clips_protecting_videos(sanitized_clips, media_map, clips_budget)

    edl.clips = sanitized_clips
    edl.target_duration_sec = target
    # Strictly no member names anywhere in the video (including outro credits)
    edl.credits = []
    return edl


class Director(ABC):
    """Abstract base class for Stage 3 EDL generation."""

    @abstractmethod
    def direct(
        self,
        candidates: list[MediaItem],
        features: dict[str, VisionFeatures],
        music_library: list[MusicTrack],
        duration_plan: DurationPlan,
        title: str,
        subtitle: str,
        scenic_ratio: Optional[float] = None,
        geo_clusters: Optional[list[GeoCluster]] = None,
        enable_captions: bool = True,
        quotes: Optional[list[QuoteEntry]] = None,
        menus: Optional[list[MenuHighlightEntry]] = None,
        trip_story_summary: str = "",
        past_titles: Optional[list[str]] = None,
        scenic_ratio_is_recommendation: bool = False,
        used_music_ids: Optional[list[str]] = None,
    ) -> EditDecisionList:
        raise NotImplementedError


def _interleave_by_cluster(ranked: list[MediaItem]) -> list[MediaItem]:
    """Order items by round-robin across location clusters so every stop gets coverage."""
    buckets: dict[str, list[MediaItem]] = {}
    for item in ranked:
        buckets.setdefault(item.cluster_id or "_nogps", []).append(item)

    if len(buckets) <= 1:
        return ranked

    return [
        item
        for group in zip_longest(*buckets.values())
        for item in group
        if item is not None
    ]


def _pick_with_scenic_ratio(
    ranked: list[MediaItem],
    features: dict[str, VisionFeatures],
    target_count: int,
    scenic_ratio: Optional[float],
) -> list[MediaItem]:
    """Select target_count items honoring requested pure-scenic ratio and cluster diversity."""
    balanced = _interleave_by_cluster(ranked)
    if scenic_ratio is None:
        return balanced[:target_count]

    clamped = min(max(scenic_ratio, 0.0), 1.0)
    target_scenic = round(target_count * clamped)
    target_people = target_count - target_scenic

    scenic_pool: list[MediaItem] = []
    people_pool: list[MediaItem] = []
    for m in balanced:
        feat = features.get(m.media_id)
        if feat and feat.photo_category:
            is_scenic = feat.photo_category in ("scenic", "food")
        else:
            is_scenic = (feat.face_count if feat else 0) == 0
        if is_scenic:
            scenic_pool.append(m)
        else:
            people_pool.append(m)

    picked = scenic_pool[:target_scenic] + people_pool[:target_people]
    if len(picked) < target_count:
        picked_ids = {m.media_id for m in picked}
        for m in balanced:
            if m.media_id not in picked_ids:
                picked.append(m)
                if len(picked) >= target_count:
                    break
    return picked[:target_count]


class LocalHeuristicDirector(Director):
    """Deterministic offline director using Vision scores, GPS clusters, and chronological order."""

    _MOTIONS: list[MotionType] = ["zoom_in", "pan_right", "zoom_out", "pan_left"]
    last_model_used: str = "local-heuristic"

    def direct(
        self,
        candidates: list[MediaItem],
        features: dict[str, VisionFeatures],
        music_library: list[MusicTrack],
        duration_plan: DurationPlan,
        title: str,
        subtitle: str,
        scenic_ratio: Optional[float] = None,
        geo_clusters: Optional[list[GeoCluster]] = None,
        enable_captions: bool = True,
        quotes: Optional[list[QuoteEntry]] = None,
        menus: Optional[list[MenuHighlightEntry]] = None,
        trip_story_summary: str = "",
        past_titles: Optional[list[str]] = None,
        scenic_ratio_is_recommendation: bool = False,
        used_music_ids: Optional[list[str]] = None,
    ) -> EditDecisionList:
        media_map = {m.media_id: m for m in candidates}
        ranked = sorted(
            candidates,
            key=lambda m: features[m.media_id].overall_score if m.media_id in features else 0.0,
            reverse=True,
        )
        picked = _pick_with_scenic_ratio(
            ranked,
            features,
            duration_plan.target_clip_count,
            None if scenic_ratio_is_recommendation else scenic_ratio,
        )
        # Re-order chronologically for natural travel story progression
        picked.sort(key=lambda m: m.captured_at.timestamp() if m.captured_at else 0.0)

        n = len(picked)
        per_clip = duration_plan.target_duration_sec / max(n, 1)
        clips: list[EDLClip] = []
        for idx, item in enumerate(picked):
            if idx == 0:
                role: NarrativeRole = "intro"
            elif idx == n - 1:
                role = "outro"
            elif idx >= n // 2:
                role = "climax"
            else:
                role = "build"

            feat = features.get(item.media_id)
            feat_lm = sanitize_location_label(feat.landmarks[0]) if feat and feat.landmarks else None
            landmark = feat_lm or sanitize_location_label(item.spot_name)
            start_sec = 0.0
            end_sec = 0.0
            if item.media_type == "video":
                max_v_cap = DEFAULT_STATIC_SCENERY_MAX_SEC if (feat and feat.video_is_static_scenery) else DEFAULT_VIDEO_MAX_SEC
                if (
                    feat is not None
                    and feat.recommended_start_sec is not None
                    and feat.recommended_end_sec is not None
                ):
                    start_sec, end_sec = clamp_video_segment(
                        feat.recommended_start_sec,
                        feat.recommended_end_sec,
                        item.duration_sec,
                        max_sec=max_v_cap,
                    )
                else:
                    start_sec, end_sec = compute_fallback_video_segment(item.duration_sec, max_sec=max_v_cap)
                clip_dur = round(max(0.1, end_sec - start_sec), 3)
            else:
                clip_dur = round(per_clip, 3)

            clips.append(
                EDLClip(
                    media_id=item.media_id,
                    media_type=item.media_type,
                    start_sec=round(start_sec, 3),
                    end_sec=round(end_sec, 3),
                    duration_sec=clip_dur,
                    motion=self._MOTIONS[idx % len(self._MOTIONS)],
                    landmark_label=landmark,
                    caption_text=None,
                    award_badge=None,
                    narrative_role=role,
                )
            )

        story_cards: list[StoryCard] = []

        music_candidates = _filter_and_shuffle_music(music_library, used_music_ids, shuffle=False)
        music_id = music_candidates[0].music_id if music_candidates else "none"
        edl = EditDecisionList(
            title=title,
            subtitle=subtitle,
            music_id=music_id,
            target_duration_sec=duration_plan.target_duration_sec,
            clips=clips,
            story_cards=story_cards,
            credits=[],
            updated_story_summary=trip_story_summary,
        )
        return _sanitize_edl(
            edl,
            media_map,
            features,
            music_library,
            duration_plan,
            enable_captions=enable_captions,
            quotes=quotes,
            menus=menus,
            fallback_subtitle=subtitle,
        )


class GeminiDirector(Director):
    """Multimodal AI Director using Google Gemini Structured Outputs with automatic model fallback."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-4-hydrogen",
        fallback_models: Optional[list[str]] = None,
        retry_delay_sec: float = 2.0,
        max_retries: int = 1,
    ) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiDirector.")
        self.api_key = api_key
        chain = [model_name] + (fallback_models if fallback_models is not None else DEFAULT_GEMINI_FALLBACK_CHAIN)
        # Deduplicate while preserving priority order (4-hydrogen > 3.8 > 3.6 > 3.5 > 3.5-lite)
        self.model_chain: list[str] = list(dict.fromkeys(chain))
        self.retry_delay_sec = max(0.0, float(retry_delay_sec))
        self.max_retries = max(0, int(max_retries))
        self.last_model_used: str = ""

    def direct(
        self,
        candidates: list[MediaItem],
        features: dict[str, VisionFeatures],
        music_library: list[MusicTrack],
        duration_plan: DurationPlan,
        title: str,
        subtitle: str,
        scenic_ratio: Optional[float] = None,
        geo_clusters: Optional[list[GeoCluster]] = None,
        enable_captions: bool = True,
        quotes: Optional[list[QuoteEntry]] = None,
        menus: Optional[list[MenuHighlightEntry]] = None,
        trip_story_summary: str = "",
        past_titles: Optional[list[str]] = None,
        scenic_ratio_is_recommendation: bool = False,
        used_music_ids: Optional[list[str]] = None,
    ) -> EditDecisionList:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.api_key)
        media_map = {m.media_id: m for m in candidates}

        asset_summaries = []
        contents: list[object] = []

        for item in candidates:
            feat = features.get(item.media_id, VisionFeatures(media_id=item.media_id))
            photo_category = feat.photo_category or ("scenic" if feat.face_count == 0 else "people")
            is_pure_scenic = (
                feat.photo_category == "scenic"
                if feat.photo_category
                else feat.face_count == 0
            )
            asset_summaries.append(
                {
                    "media_id": item.media_id,
                    "type": item.media_type,
                    "captured_at": item.captured_at.isoformat() if item.captured_at else None,
                    "duration_sec": round(item.duration_sec, 2),
                    "orientation": "landscape" if item.is_landscape else "portrait_or_square",
                    "sharpness": feat.sharpness_score,
                    "face_count": feat.face_count,
                    "photo_category": photo_category,
                    "decision_score": feat.decision_score,
                    "decision_dim_scores": feat.decision_dim_scores,
                    "is_pure_scenic": is_pure_scenic,
                    "joy_score": feat.joy_score,
                    "landmarks": feat.landmarks,
                    "labels": feat.labels[:5],
                    "lat": item.lat,
                    "lng": item.lng,
                    "spot_name": item.spot_name,
                    "cluster_id": item.cluster_id,
                    "quote_text": item.quote_text,
                    "quote_speaker": None if item.is_anonymous_quote else item.quote_speaker,
                    "is_anonymous_quote": item.is_anonymous_quote,
                    "uploader": None if item.is_anonymous_quote else item.uploader,
                    "award_title": item.award_title,
                    "award_rank": item.award_rank,
                    "recommended_start_sec": feat.recommended_start_sec,
                    "recommended_end_sec": feat.recommended_end_sec,
                    "video_highlight_reason": feat.video_highlight_reason or None,
                    "video_is_static_scenery": feat.video_is_static_scenery if item.media_type == "video" else False,
                }
            )

        cluster_summaries = [
            {
                "cluster_id": cl.cluster_id,
                "center_lat": cl.center_lat,
                "center_lng": cl.center_lng,
                "place_name": cl.place_name,
                "asset_count": len(cl.media_ids),
            }
            for cl in (geo_clusters or [])
        ]

        music_candidates = _filter_and_shuffle_music(music_library, used_music_ids, shuffle=True)
        music_summaries = [
            {
                "music_id": m.music_id,
                "title": m.title,
                "category": m.category,
                "mood_tags": m.mood_tags,
            }
            for m in music_candidates
        ]

        board_quotes_summaries = [
            {
                "id": q.id,
                "date": q.date,
                "text": q.text[:140],
            }
            for q in (quotes or [])[:15]
            if q.text and q.text.strip() and not q.media_files and not q.media
        ]

        ai_menus_summaries = [
            {
                "id": m.id,
                "restaurant_type": m.restaurantType or m.title,
                "must_try": m.mustTry[:4],
                "summary": m.summary[:100],
                "date": m.date,
            }
            for m in (menus or [])[:10]
            if (m.mustTry or m.summary)
        ]

        scenic_instruction = ""
        if scenic_ratio is not None:
            clamped = min(max(scenic_ratio, 0.0), 1.0)
            scenic_pct = int(round(clamped * 100))
            target_scenic = round(duration_plan.target_clip_count * clamped)
            target_people = duration_plan.target_clip_count - target_scenic
            if scenic_ratio_is_recommendation:
                scenic_instruction = (
                    f"\n7. AI 選片比例建議（軟參考）：根據前面素材池品質統計，建議風景／非人物比例約為 {scenic_pct}%"
                    f"（約 {target_scenic} 個風景或美食片段 + 約 {target_people} 個人物/團體片段）；"
                    f"此為軟性參考建議，請自由依故事流暢度、畫面張力與多樣性彈性微調最終比例。"
                )
            else:
                scenic_instruction = (
                    f"\n7. 純風景照比例控制（重要）：使用者指定純風景照（is_pure_scenic=true, face_count=0）"
                    f"比例約為 {scenic_pct}%（約 {target_scenic} 個純風景片段 + 約 {target_people} 個人物/團體片段），"
                    f"請盡量精準符合此比例（若某一類素材數量不足則以現有素材補足）。"
                )

        story_card_instruction = (
            "\n8. 留言板內容、菜單照片標示與去稱呼規則（重要）："
            "\n   - 全片嚴禁出現任何發言者或團員名字（包含 caption_text、story_cards 與 credits，credits 一律回傳 []）。"
            "\n   - 若入選照片本身帶有 quote_text，系統會自動補上該留言內容；你也可在 caption_text 保留精煉原句（不可寫出名字，不限 18 字）；其餘無留言照片（包含菜單翻譯照片）保持 caption_text=null。"
            "\n   - 禁止生成任何獨立轉場卡片牆（包含留言卡與美食卡），story_cards 一律設為 []。"
            "\n   - 若選中來自 AI 菜單翻譯的照片，只須在該片段的 landmark_label 填寫該張照片的大區地名或行程主要景點名（參考 spot_name / location_clusters.place_name），嚴禁填入具體小店名、餐廳分類詞（如「專賣店」「咖啡廳」「烘焙甜點」）或菜色明細。"
            if enable_captions
            else "\n8. 定位與留言輔助：請參考 location_clusters、board_quotes 與 ai_menus 進行選片與排序，但所有片段的 caption_text 設為 null，story_cards 設為 []，credits 設為 []。"
        )

        memory_section = ""
        if trip_story_summary or past_titles:
            past_titles_str = "、".join(past_titles or []) or "（無）"
            memory_section = (
                f"\n\n【前情提要（僅供延續敘事氛圍與避免標題撞名，嚴禁拿前情提要的舊事件製作本集 story_cards）】\n"
                f"前幾集標題：{past_titles_str}\n"
                f"旅程累積記憶：{trip_story_summary or '（尚無）'}"
            )

        prompt = f"""
你是一位專業的旅遊短影音導演。請根據以下候選素材的視覺特徵、GPS 定位分群、本集新留言板、AI 菜單翻譯精華與縮圖，編排一支精采、有回憶感的直式旅遊精華短片。

任務要求：
1. 目標總長度：{duration_plan.target_duration_sec} 秒（請讓所有 clips 的 duration_sec 總和盡量等於 {duration_plan.target_duration_sec} 秒）。
2. 建議選取片段數：介於 {duration_plan.min_clips} 到 {duration_plan.max_clips} 個不重複素材（目標約 {duration_plan.target_clip_count} 個），請嚴格依照素材的拍攝時間（captured_at）先後順序排列，呈現真實旅途回憶動線。
3. 多樣性原則與地點標籤：優先選擇有微笑人臉、著名地標、任務冠軍作品（award_title）、構圖豐富或帶有故事感的畫面，同一個大地區的素材請集中連貫安排，避免跨城市來回跳動；畫面不顯示任何獎項名稱（award_badge 一律設為 null）。每個片段的 landmark_label 僅可填寫大區域地名或行程表主要景點名（嚴格參考 spot_name 或 location_clusters.place_name），且**必須強制使用台灣繁體中文（嚴禁英文、日文平假名／片假名或簡體中文；若原始資料為英文、日文或簡體中文請自動譯為自然繁體中文地名）**，嚴禁填入具體小店名、餐廳分類詞（如「專賣店」「咖啡廳」「烘焙甜點」）或「早餐時段」等時段名稱。
4. 短片處理：若選中 type="video" 的素材，請優先採用 recommended_start_sec ～ recommended_end_sec（不設強制最短秒數，可依畫面節奏自然決定；若 video_is_static_scenery=true 代表固定機位靜態風景，長度請控制在 2.0～2.8 秒以內；一般動態／人物互動影片最長不超過 6.0 秒；若為短片則直接採用原片完整區間，不強制延長或循環）。
5. 音樂匹配：從可選音樂庫中選出最適合這組素材氛圍、留言情緒與旅遊地點的 music_id（請參考 category 與 mood_tags）。
6. 簡潔日期地名標題：主標題 title 請一律採用「日期＋繁體中文地名清單」格式（例如「2026.12.18-19 香川．滿濃町．琴平町．觀音寺市」），不要加文藝形容詞（如「光影記」「散策」「旅記」）；副標題 subtitle 請只填寫日期（例如「2026.12.18」或「2026.12.18-19」，參考 {subtitle}）。{scenic_instruction}{story_card_instruction}
9. 旅程記憶壓縮（updated_story_summary）：請結合【前情提要】與本集新發生的亮點（關鍵景點、吃過的餐廳美食、搞笑事件或任務冠軍），輸出更新後的「按日／按集條列式」繁體中文旅程記憶摘要（400～600 字以內，每集約 1～2 句精煉重點，供下一集延續敘事）。{memory_section}

景點空間分群摘要 (JSON)：
{json.dumps(cluster_summaries, ensure_ascii=False, indent=2)}

本集新留言板內容 (JSON)：
{json.dumps(board_quotes_summaries, ensure_ascii=False, indent=2)}

本集新 AI 菜單翻譯精華 (JSON)：
{json.dumps(ai_menus_summaries, ensure_ascii=False, indent=2)}

候選素材清單 (JSON)：
{json.dumps(asset_summaries, ensure_ascii=False, indent=2)}

可選音樂庫 (JSON)：
{json.dumps(music_summaries, ensure_ascii=False, indent=2)}
""".strip()

        contents.append(prompt)
        for item in candidates:
            thumb_path = item.thumbnail_path or (item.file_path if item.media_type == "photo" else None)
            if thumb_path and thumb_path.exists():
                mime = _IMAGE_MIME_BY_EXT.get(thumb_path.suffix.lower())
                if not mime:
                    continue
                contents.append(f"Asset media_id={item.media_id} ({item.media_type}):")
                contents.append(
                    types.Part.from_bytes(
                        data=thumb_path.read_bytes(),
                        mime_type=mime,
                    )
                )

        last_err: Optional[Exception] = None
        response = None
        for candidate_model in self.model_chain:
            for attempt in range(self.max_retries + 1):
                try:
                    print(f"[Director] Trying Gemini model: {candidate_model}")
                    response = client.models.generate_content(
                        model=candidate_model,
                        contents=contents,
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=EditDecisionList,
                            temperature=0.4,
                        ),
                    )
                    self.last_model_used = candidate_model
                    print(f"[Director] Success with model: {candidate_model}")
                    break
                except Exception as exc:
                    last_err = exc
                    if is_retryable_gemini_error(exc) and attempt < self.max_retries:
                        print(
                            f"[Director] Model {candidate_model} hit transient error ({exc}); "
                            f"retrying in {self.retry_delay_sec:.1f}s..."
                        )
                        if self.retry_delay_sec > 0:
                            time.sleep(self.retry_delay_sec)
                        continue
                    print(f"[Director] Model {candidate_model} failed ({type(exc).__name__}: {exc}), trying fallback...")
                    break
            if response is not None:
                break

        if response is None:
            raise RuntimeError(f"All Gemini models failed: {self.model_chain}") from last_err

        parsed = response.parsed
        if isinstance(parsed, EditDecisionList):
            edl = parsed
        else:
            edl = EditDecisionList.model_validate_json(response.text)

        return _sanitize_edl(
            edl,
            media_map,
            features,
            music_library,
            duration_plan,
            enable_captions=enable_captions,
            quotes=quotes,
            menus=menus,
            fallback_subtitle=subtitle,
        )
