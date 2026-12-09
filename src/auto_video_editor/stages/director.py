from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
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
    MotionType,
    MusicTrack,
    NarrativeRole,
    VisionFeatures,
)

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


def _sanitize_edl(
    edl: EditDecisionList,
    media_map: dict[str, MediaItem],
    features_map: dict[str, VisionFeatures],
    music_library: list[MusicTrack],
    duration_plan: DurationPlan,
    enable_captions: bool = True,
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
            max_dur = max(1.0, item.duration_sec)
            start = max(0.0, min(clip.start_sec, max(0.0, max_dur - 1.0)))
            end = min(max_dur, max(start + 1.0, clip.end_sec if clip.end_sec > start else start + clip.duration_sec))
            clip.start_sec = round(start, 3)
            clip.end_sec = round(end, 3)
            clip.duration_sec = round(max(1.0, end - start), 3)
        else:
            clip.start_sec = 0.0
            clip.end_sec = 0.0
            clip.duration_sec = round(max(1.0, min(clip.duration_sec, 6.0)), 3)

        if not clip.landmark_label:
            feat = features_map.get(item.media_id)
            if feat and feat.landmarks:
                clip.landmark_label = feat.landmarks[0]
            elif item.spot_name:
                clip.landmark_label = item.spot_name

        if not enable_captions:
            clip.caption_text = None
        elif clip.caption_text:
            cap = " ".join(clip.caption_text.split())
            if item.is_anonymous_quote:
                cap = _strip_anonymous_attribution(cap, item.uploader)
            if len(cap) > 26:
                cap = cap[:25] + "…"
            clip.caption_text = cap or None

        sanitized_clips.append(clip)

    if not sanitized_clips:
        # Fallback if model returned no valid media_ids
        fallback_items = list(media_map.values())[: duration_plan.target_clip_count]
        for idx, item in enumerate(fallback_items):
            sanitized_clips.append(
                EDLClip(
                    media_id=item.media_id,
                    media_type=item.media_type,
                    start_sec=0.0,
                    end_sec=min(item.duration_sec, duration_plan.avg_clip_sec) if item.media_type == "video" else 0.0,
                    duration_sec=duration_plan.avg_clip_sec,
                    motion="zoom_in" if idx % 2 == 0 else "zoom_out",
                    landmark_label=item.spot_name,
                    caption_text=_format_concise_caption(item) if enable_captions else None,
                )
            )

    # Rescale durations proportionally to match target_duration_sec
    total = sum(c.duration_sec for c in sanitized_clips)
    target = duration_plan.target_duration_sec
    if total > 0:
        scale = target / total
        for c in sanitized_clips:
            c.duration_sec = round(max(1.0, c.duration_sec * scale), 3)
            if c.media_type == "video":
                item = media_map[c.media_id]
                if item.duration_sec > 0:
                    c.end_sec = round(min(item.duration_sec, c.start_sec + c.duration_sec), 3)

    edl.clips = sanitized_clips
    edl.target_duration_sec = target
    selected_items = [media_map[c.media_id] for c in sanitized_clips if c.media_id in media_map]
    non_anon_uploaders = [m.uploader for m in selected_items if not m.is_anonymous_quote]
    if edl.credits:
        anon_uploaders = {m.uploader for m in selected_items if m.is_anonymous_quote and m.uploader != "Traveler"}
        edl.credits = _filter_credits([c for c in edl.credits if c not in anon_uploaders])
    if not edl.credits:
        edl.credits = _filter_credits(non_anon_uploaders)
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
        if (feat.face_count if feat else 0) == 0:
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
    ) -> EditDecisionList:
        media_map = {m.media_id: m for m in candidates}
        ranked = sorted(
            candidates,
            key=lambda m: features[m.media_id].overall_score if m.media_id in features else 0.0,
            reverse=True,
        )
        picked = _pick_with_scenic_ratio(
            ranked, features, duration_plan.target_clip_count, scenic_ratio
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
            landmark = (feat.landmarks[0] if feat and feat.landmarks else None) or item.spot_name
            start_sec = 0.0
            end_sec = 0.0
            if item.media_type == "video":
                clip_len = min(item.duration_sec, max(1.0, per_clip))
                start_sec = max(0.0, (item.duration_sec - clip_len) / 2.0)
                end_sec = start_sec + clip_len

            clips.append(
                EDLClip(
                    media_id=item.media_id,
                    media_type=item.media_type,
                    start_sec=round(start_sec, 3),
                    end_sec=round(end_sec, 3),
                    duration_sec=round(per_clip, 3),
                    motion=self._MOTIONS[idx % len(self._MOTIONS)],
                    landmark_label=landmark,
                    caption_text=_format_concise_caption(item) if enable_captions else None,
                    narrative_role=role,
                )
            )

        music_id = music_library[0].music_id if music_library else "none"
        edl = EditDecisionList(
            title=title,
            subtitle=subtitle,
            music_id=music_id,
            target_duration_sec=duration_plan.target_duration_sec,
            clips=clips,
            credits=sorted({m.uploader for m in candidates if m.uploader and m.uploader != "無名"}),
        )
        return _sanitize_edl(
            edl,
            media_map,
            features,
            music_library,
            duration_plan,
            enable_captions=enable_captions,
        )


class GeminiDirector(Director):
    """Multimodal AI Director using Google Gemini Structured Outputs with automatic model fallback."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-4-hydrogen",
        fallback_models: Optional[list[str]] = None,
    ) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiDirector.")
        self.api_key = api_key
        chain = [model_name] + (fallback_models if fallback_models is not None else DEFAULT_GEMINI_FALLBACK_CHAIN)
        # Deduplicate while preserving priority order (4 > 3.8 > 3.7 > 3.6 > 3.5)
        self.model_chain: list[str] = list(dict.fromkeys(chain))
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
    ) -> EditDecisionList:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.api_key)
        media_map = {m.media_id: m for m in candidates}

        asset_summaries = []
        contents: list[object] = []

        for item in candidates:
            feat = features.get(item.media_id, VisionFeatures(media_id=item.media_id))
            asset_summaries.append(
                {
                    "media_id": item.media_id,
                    "type": item.media_type,
                    "captured_at": item.captured_at.isoformat() if item.captured_at else None,
                    "duration_sec": round(item.duration_sec, 2),
                    "orientation": "landscape" if item.is_landscape else "portrait_or_square",
                    "sharpness": feat.sharpness_score,
                    "face_count": feat.face_count,
                    "is_pure_scenic": feat.face_count == 0,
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

        music_summaries = [
            {
                "music_id": m.music_id,
                "title": m.title,
                "category": m.category,
                "mood_tags": m.mood_tags,
            }
            for m in music_library
        ]

        scenic_instruction = ""
        if scenic_ratio is not None:
            clamped = min(max(scenic_ratio, 0.0), 1.0)
            scenic_pct = int(round(clamped * 100))
            target_scenic = round(duration_plan.target_clip_count * clamped)
            target_people = duration_plan.target_clip_count - target_scenic
            scenic_instruction = (
                f"\n7. 純風景照比例控制（重要）：使用者指定純風景照（is_pure_scenic=true, face_count=0）"
                f"比例約為 {scenic_pct}%（約 {target_scenic} 個純風景片段 + 約 {target_people} 個人物/團體片段），"
                f"請盡量精準符合此比例（若某一類素材數量不足則以現有素材補足）。"
            )

        caption_instruction = (
            "\n8. 留言金句與定位智慧剪輯："
            "\n   - 請參考 location_clusters 與每個素材的 cluster_id、spot_name、lat/lng，確保各個主要停留站點皆有代表性畫面入選，並依旅遊動線自然推進。"
            "\n   - 若素材尚未標註 landmarks 但可由座標 (lat, lng) 與縮圖辨識地點，請於 landmark_label 填入簡短繁體中文地名。"
            "\n   - 帶有 quote_text 的素材代表團員留下故事或情緒，請優先考慮入選；並可從中提煉 ≤ 18 字的極簡金句填入 caption_text（若無適合留言則設為 null）。若 is_anonymous_quote=true，caption_text 絕對不可寫出作者名字。"
            if enable_captions
            else "\n8. 定位與留言輔助：請參考 location_clusters 與 quote_text 的情緒故事性進行選片與排序，但所有片段的 caption_text 必須設為 null。"
        )

        prompt = f"""
你是一位專業的旅遊短影音導演。請根據以下候選素材的視覺特徵、GPS 定位分群、團員留言與縮圖，編排一支精采的直式旅遊精華短片。

任務要求：
1. 目標總長度：{duration_plan.target_duration_sec} 秒（請讓所有 clips 的 duration_sec 總和盡量等於 {duration_plan.target_duration_sec} 秒）。
2. 建議選取片段數：介於 {duration_plan.min_clips} 到 {duration_plan.max_clips} 個不重複素材（目標約 {duration_plan.target_clip_count} 個），依「起 (intro) -> 承 (build) -> 轉 (climax) -> 合 (outro)」敘事節奏排列。
3. 多樣性原則：優先選擇有微笑人臉、著名地標、構圖豐富或帶有精彩留言的畫面，避免連續出現相同場景。
4. 短片處理：若選中 type="video" 的素材，請設定合理的 start_sec 與 end_sec（區間長度需 >= 1.0 秒且不超過該影片的 duration_sec）。
5. 音樂匹配：從可選音樂庫中選出最適合這組素材氛圍、留言情緒與旅遊地點的 music_id（請參考 category 與 mood_tags）。
6. 標題與字幕：主標題可參考「{title}」（可微調得更有故事感），副標題參考「{subtitle}」。{scenic_instruction}{caption_instruction}

景點空間分群摘要 (JSON)：
{json.dumps(cluster_summaries, ensure_ascii=False, indent=2)}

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
                print(f"[Director] Model {candidate_model} failed ({type(exc).__name__}: {exc}), trying fallback...")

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
        )
