from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field


MediaType = Literal["photo", "video"]
PaceType = Literal["relaxed", "balanced", "energetic"]
MotionType = Literal["zoom_in", "zoom_out", "pan_left", "pan_right", "static"]
NarrativeRole = Literal["intro", "build", "climax", "outro"]
PipelineStatus = Literal["rendered", "deferred"]


class MediaItem(BaseModel):
    """Represents a raw local or remote media asset (photo or video clip)."""

    media_id: str
    file_path: Path
    media_type: MediaType
    width: int
    height: int
    duration_sec: float = 0.0
    captured_at: Optional[datetime] = None
    uploader: str = "Traveler"
    thumbnail_path: Optional[Path] = None
    lat: Optional[float] = None
    lng: Optional[float] = None
    spot_name: Optional[str] = None
    cluster_id: Optional[str] = None
    quote_text: Optional[str] = None
    quote_speaker: Optional[str] = None
    is_anonymous_quote: bool = False

    @property
    def aspect_ratio(self) -> float:
        return self.width / max(self.height, 1)

    @property
    def is_landscape(self) -> bool:
        return self.aspect_ratio > 1.15


class VisionFeatures(BaseModel):
    """Visual analysis metadata produced by Stage 2."""

    media_id: str
    phash: str = ""
    sharpness_score: float = 0.0
    face_count: int = 0
    joy_score: float = 0.0
    focal_x: float = 0.5
    focal_y: float = 0.5
    landmarks: list[str] = Field(default_factory=list)
    labels: list[str] = Field(default_factory=list)
    overall_score: float = 0.0


class MusicTrack(BaseModel):
    """Metadata for an available BGM track."""

    music_id: str
    title: str
    artist: str = ""
    category: str = ""
    filename: str
    file_path: Optional[Path] = None
    mood_tags: list[str] = Field(default_factory=list)
    license_note: str = ""
    source_url: str = ""


class QuoteEntry(BaseModel):
    """Message board quote aligned with Firestore /trips/{tripId}/quotes."""

    id: str = ""
    text: str = ""
    speaker: str = ""
    isAnonymous: bool = False
    lat: Optional[float] = None
    lng: Optional[float] = None
    date: str = ""
    createdAtMs: Optional[int] = None
    media_files: list[str] = Field(default_factory=list)
    media: list[dict] = Field(default_factory=list)


class SpotEntry(BaseModel):
    """Trip POI spot aligned with trips/<tripId>/data.js mapSpots/itinerary."""

    name: str
    lat: float
    lng: float
    category: str = ""
    desc: str = ""


class GeoCluster(BaseModel):
    """Spatio-temporal stop cluster derived from media GPS coordinates."""

    cluster_id: str
    center_lat: float
    center_lng: float
    place_name: Optional[str] = None
    media_ids: list[str] = Field(default_factory=list)


class DurationPlan(BaseModel):
    """Target clip count and candidate pool sizing derived from desired duration."""

    target_duration_sec: float
    pace: PaceType
    avg_clip_sec: float
    target_clip_count: int
    min_clips: int
    max_clips: int
    candidate_pool_size: int


class EDLClip(BaseModel):
    """Single segment in the Edit Decision List."""

    media_id: str
    media_type: MediaType = "photo"
    start_sec: float = 0.0
    end_sec: float = 0.0
    duration_sec: float = 2.2
    motion: MotionType = "zoom_in"
    landmark_label: Optional[str] = None
    caption_text: Optional[str] = None
    narrative_role: NarrativeRole = "build"


class EditDecisionList(BaseModel):
    """Structured director output consumed by audio beat-snapping and rendering."""

    title: str
    subtitle: str = ""
    music_id: str
    target_duration_sec: float
    clips: list[EDLClip]
    credits: list[str] = Field(default_factory=list)


class AudioPlan(BaseModel):
    """Audio trimming and beat-snapping result from Stage 4."""

    music_id: str
    music_path: Path
    bgm_start_sec: float
    target_duration_sec: float
    music_credit: str = ""
    beat_times: list[float] = Field(default_factory=list)
    snapped_durations: list[float] = Field(default_factory=list)


class PipelineReport(BaseModel):
    """Summary report written alongside the rendered highlight video (or deferral notice)."""

    status: PipelineStatus = "rendered"
    defer_reason: str = ""
    output_video_path: Optional[Path] = None
    edl_path: Optional[Path] = None
    target_duration_sec: float = 0.0
    actual_duration_sec: float = 0.0
    total_raw_media: int = 0
    deduplicated_candidates: int = 0
    required_min_assets: int = 15
    selected_clip_count: int = 0
    music_used: str = "none"
    music_artist: str = ""
    music_license_note: str = ""
    music_credit: str = ""
    bgm_start_sec: float = 0.0
    vision_backend: str = ""
    director_backend: str = ""
    director_model_used: str = ""
    scenic_ratio_requested: Optional[float] = None
    geo_clusters_count: int = 0
    quotes_matched_count: int = 0
    featured_landmarks: list[str] = Field(default_factory=list)
