from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
from PIL import ExifTags, Image, ImageOps

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass

from ..models import MediaItem

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v"}


class MediaSource(ABC):
    """Abstract base class for loading media assets (local folder, GDrive, etc.)."""

    @abstractmethod
    def load_media(self, temp_dir: Path) -> list[MediaItem]:
        """Discover and normalize media items, generating thumbnails in temp_dir."""
        raise NotImplementedError


def _parse_exif_datetime(img: Image.Image, fallback_path: Path) -> datetime:
    """Extract EXIF DateTimeOriginal or fall back to file modification time."""
    try:
        exif = img.getexif()
        if exif:
            tag_map = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
            raw_dt = tag_map.get("DateTimeOriginal") or tag_map.get("DateTime")
            if isinstance(raw_dt, str):
                return datetime.strptime(raw_dt.strip(), "%Y:%m:%d %H:%M:%S")
    except Exception:
        pass
    return datetime.fromtimestamp(fallback_path.stat().st_mtime)


def _make_thumbnail(img: Image.Image, dest_path: Path, max_dim: int = 768) -> Path:
    """Save an oriented JPEG thumbnail for Vision/Gemini analysis."""
    thumb = img.convert("RGB")
    thumb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    thumb.save(dest_path, format="JPEG", quality=85)
    return dest_path


def _inspect_video(video_path: Path, thumb_path: Path) -> Optional[tuple[int, int, float, Path]]:
    """Read video dimensions, duration, and save middle keyframe thumbnail."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_sec = frame_count / max(fps, 1.0)

        mid_frame_idx = max(0, frame_count // 2)
        cap.set(cv2.CAP_PROP_POS_FRAMES, mid_frame_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if not ok or frame is None:
            return None

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        _make_thumbnail(pil_img, thumb_path)
        return width, height, float(duration_sec), thumb_path
    finally:
        cap.release()


class LocalFolderSource(MediaSource):
    """Loads photos and short videos from a local directory."""

    def __init__(self, folder: Path, default_uploader: str = "Traveler") -> None:
        self.folder = Path(folder)
        self.default_uploader = default_uploader

    def load_media(self, temp_dir: Path) -> list[MediaItem]:
        if not self.folder.exists() or not self.folder.is_dir():
            raise FileNotFoundError(f"Input folder does not exist: {self.folder}")

        thumbs_dir = temp_dir / "thumbnails"
        thumbs_dir.mkdir(parents=True, exist_ok=True)

        items: list[MediaItem] = []
        files = sorted(
            (p for p in self.folder.rglob("*") if p.is_file()),
            key=lambda p: p.name.lower(),
        )

        idx = 0
        for file_path in files:
            ext = file_path.suffix.lower()
            if ext in IMAGE_EXTENSIONS:
                try:
                    with Image.open(file_path) as raw_img:
                        captured_at = _parse_exif_datetime(raw_img, file_path)
                        oriented = ImageOps.exif_transpose(raw_img)
                        width, height = oriented.size
                        idx += 1
                        media_id = f"m_{idx:04d}_{file_path.stem[:24]}"
                        thumb_path = _make_thumbnail(oriented, thumbs_dir / f"{media_id}.jpg")
                        items.append(
                            MediaItem(
                                media_id=media_id,
                                file_path=file_path.resolve(),
                                media_type="photo",
                                width=width,
                                height=height,
                                duration_sec=0.0,
                                captured_at=captured_at,
                                uploader=self.default_uploader,
                                thumbnail_path=thumb_path,
                            )
                        )
                except Exception:
                    continue
            elif ext in VIDEO_EXTENSIONS:
                idx += 1
                media_id = f"m_{idx:04d}_{file_path.stem[:24]}"
                thumb_path = thumbs_dir / f"{media_id}.jpg"
                info = _inspect_video(file_path, thumb_path)
                if info is None:
                    continue
                width, height, duration_sec, saved_thumb = info
                captured_at = datetime.fromtimestamp(file_path.stat().st_mtime)
                items.append(
                    MediaItem(
                        media_id=media_id,
                        file_path=file_path.resolve(),
                        media_type="video",
                        width=width,
                        height=height,
                        duration_sec=duration_sec,
                        captured_at=captured_at,
                        uploader=self.default_uploader,
                        thumbnail_path=saved_thumb,
                    )
                )

        items.sort(key=lambda m: m.captured_at or datetime.min)
        return items
