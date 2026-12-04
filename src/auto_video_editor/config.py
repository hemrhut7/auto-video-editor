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

DEFAULT_MODULE_ROOT = Path(__file__).resolve().parents[2]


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
    target_duration_sec: float = 30.0
    pace: PaceType = "balanced"
    title: str = "Travel Highlights"
    subtitle: str = ""
    vision_backend: Literal["gcp", "local"] = "gcp"
    director_backend: Literal["gemini", "local"] = "gemini"
    gemini_model: str = "gemini-2.5-flash"
    gemini_api_key: Optional[str] = None
    google_application_credentials: Optional[str] = None
    music_dir: Path = field(default_factory=lambda: DEFAULT_MODULE_ROOT / "assets" / "music")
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
        env_model = os.getenv("GEMINI_MODEL")
        if env_model and self.gemini_model == "gemini-2.5-flash":
            self.gemini_model = env_model
        if not self.google_application_credentials:
            creds = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
            if creds:
                creds_path = Path(creds)
                if not creds_path.is_absolute():
                    creds_path = (DEFAULT_MODULE_ROOT / creds_path).resolve()
                self.google_application_credentials = str(creds_path)
                os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = self.google_application_credentials
