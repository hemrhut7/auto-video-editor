from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

from dotenv import load_dotenv

from .models import PaceType


PACE_AVG_SECONDS: dict[PaceType, float] = {
    "relaxed": 3.0,
    "balanced": 2.2,
    "energetic": 1.5,
}

PACE_MAP_TRANSITION_SECONDS: dict[PaceType, float] = {
    "relaxed": 2.6,
    "balanced": 2.2,
    "energetic": 1.6,
}

DEFAULT_GEMINI_FALLBACK_CHAIN: list[str] = [
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
]

DEFAULT_MODULE_ROOT = Path(__file__).resolve().parents[2]


def find_default_music_dir() -> Path:
    """Locate the BGM library directory across editable installs, CWD, and Docker /app."""
    env_dir = os.getenv("MUSIC_DIR", "").strip()
    candidates: list[Path] = []
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.extend([
        DEFAULT_MODULE_ROOT / "assets" / "music",
        Path.cwd() / "assets" / "music",
        Path("/app/assets/music"),
    ])
    for candidate in candidates:
        if (candidate / "music_library.json").is_file():
            return candidate
    return candidates[0]


def find_default_font() -> Optional[Path]:
    """Locate a CJK-capable TrueType/Collection font on Windows or Linux."""
    candidates = [
        Path(r"C:\Windows\Fonts\msjhbd.ttc"),
        Path(r"C:\Windows\Fonts\msjh.ttc"),
        Path(r"C:\Windows\Fonts\kaiu.ttf"),
        Path(r"C:\Windows\Fonts\arial.ttf"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
        Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc"),
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


@dataclass
class PipelineConfig:
    """Configuration for all 5 stages of the auto-video-editor pipeline."""

    input_dir: Path
    output_dir: Path
    target_duration_sec: Optional[float] = None
    min_assets_30s: int = 10
    min_assets_60s: int = 30
    min_assets_90s: int = 50
    trip_days: Optional[int] = None
    seconds_per_day: float = 18.0
    duration_variance_ratio: float = 0.20
    baseline_assets_per_day: float = 12.0
    min_map_area_clips: int = 3
    pace: PaceType = "energetic"
    title: str = "Travel Highlights"
    subtitle: str = ""
    vision_backend: Literal["gcp", "local"] = "gcp"
    director_backend: Literal["gemini", "local"] = "gemini"
    gemini_model: str = "gemini-4-hydrogen"
    gemini_retry_delay_sec: float = 2.0
    enable_decision_curation: bool = True
    decision_memorable_threshold: float = 0.45
    decision_concurrency: int = 2
    enable_video_segment_selector: bool = True
    min_dynamic_duration_sec: float = 25.0
    max_dynamic_duration_sec: float = 95.0
    scenic_ratio: Optional[float] = None
    quotes_file: Optional[Path] = None
    menus_file: Optional[Path] = None
    spots_file: Optional[Path] = None
    trip_story_summary: str = ""
    highlight_mode: Literal["daily", "trip_recap"] = "daily"
    balance_per_day: bool = False
    outro_style: str = ""
    outro_duration_sec: float = 4.8
    used_outro_styles: list[str] = field(default_factory=list)
    used_music_ids: list[str] = field(default_factory=list)
    outro_route_points: list[dict] = field(default_factory=list)
    past_titles: list[str] = field(default_factory=list)
    theme_primary_color: str = ""
    theme_bg_color: str = ""
    handdrawn_map_path: Optional[Path] = None
    handdrawn_map_bounds: Optional[dict[str, float]] = None
    map_tile_source: Literal["osm", "handdrawn", "offline"] = "osm"
    enable_captions: bool = True
    enable_geocode: bool = False
    cluster_radius_m: float = 400.0
    gemini_api_key: Optional[str] = None
    gemini_api_key_free: Optional[str] = None
    google_application_credentials: Optional[str] = None
    music_dir: Path = field(default_factory=find_default_music_dir)
    workspace_tmp_dir: Path = field(default_factory=lambda: DEFAULT_MODULE_ROOT / "workspace_tmp")
    width: int = 1080
    height: int = 1920
    fps: int = 30
    font_path: Optional[Path] = field(default_factory=find_default_font)

    @classmethod
    def load_env(cls, env_path: Optional[Path] = None) -> None:
        """Load environment variables from .env if present."""
        target = env_path or (DEFAULT_MODULE_ROOT / ".env")
        if target.exists():
            load_dotenv(target, override=False)
        else:
            load_dotenv(override=False)

    def resolve_credentials(self) -> None:
        """Populate API keys and credential paths from environment variables."""
        if not self.gemini_api_key:
            self.gemini_api_key = os.getenv("GEMINI_API_KEY")
        if not self.gemini_api_key_free:
            self.gemini_api_key_free = os.getenv("GEMINI_API_KEY_FREE") or os.getenv("GEMINI_API_KEY_DEV_FREE")
        env_model = os.getenv("GEMINI_MODEL")
        if env_model and self.gemini_model == "gemini-4-hydrogen":
            # Only override default if user didn't explicitly pass a newer model via CLI
            if not env_model.startswith("gemini-2.5"):
                self.gemini_model = env_model
        if not self.google_application_credentials:
            creds = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
            if creds:
                creds_path = Path(creds)
                if not creds_path.is_absolute():
                    creds_path = (DEFAULT_MODULE_ROOT / creds_path).resolve()
                self.google_application_credentials = str(creds_path)
