from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from abc import ABC, abstractmethod
from datetime import datetime, timedelta, timezone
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


def _extract_exif_datetime(img: Image.Image) -> Optional[datetime]:
    """Extract EXIF DateTimeOriginal (Exif Sub-IFD 0x8769) or DateTime; return None if absent."""
    try:
        exif = img.getexif()
        if exif:
            raw_dt = None
            try:
                exif_sub = exif.get_ifd(0x8769)
                if exif_sub:
                    raw_dt = exif_sub.get(36867) or exif_sub.get(36868)
            except Exception:
                pass
            if not raw_dt:
                tag_map = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
                raw_dt = tag_map.get("DateTimeOriginal") or tag_map.get("DateTime")
            if isinstance(raw_dt, bytes):
                raw_dt = raw_dt.decode("ascii", errors="ignore")
            if isinstance(raw_dt, str):
                cleaned = raw_dt.strip("\x00 ").strip()
                if cleaned and not cleaned.startswith("0000:00:00"):
                    return datetime.strptime(cleaned, "%Y:%m:%d %H:%M:%S")
    except Exception:
        pass
    return None


def _parse_exif_datetime(img: Image.Image, fallback_path: Path) -> datetime:
    """Extract EXIF DateTimeOriginal (Exif Sub-IFD 0x8769) or fall back to file mtime."""
    exif_dt = _extract_exif_datetime(img)
    if exif_dt is not None:
        return exif_dt
    return datetime.fromtimestamp(fallback_path.stat().st_mtime)


def _decode_ref(val: object, default: str) -> str:
    if isinstance(val, bytes):
        return val.decode("ascii", errors="ignore").strip("\x00 ").upper() or default
    return str(val or default).strip("\x00 ").upper() or default


def _dms_to_decimal(dms: object) -> Optional[float]:
    """Convert EXIF DMS (degrees, minutes, seconds) rationals or floats to decimal degrees."""
    try:
        vals = []
        for part in dms:  # type: ignore[union-attr]
            if isinstance(part, tuple) and len(part) == 2:
                num, den = part
                if den == 0:
                    return None
                vals.append(float(num) / float(den))
            else:
                vals.append(float(part))
        if len(vals) != 3:
            return None
        val = vals[0] + vals[1] / 60.0 + vals[2] / 3600.0
        return val if math.isfinite(val) else None
    except Exception:
        return None


def _parse_exif_gps(img: Image.Image) -> Optional[tuple[float, float]]:
    """Extract decimal (lat, lng) from EXIF GPSInfo IFD (0x8825) for JPEG and HEIC."""
    try:
        exif = img.getexif()
        if not exif:
            return None
        gps_ifd = exif.get_ifd(0x8825)
        if not gps_ifd:
            return None
        lat_raw = gps_ifd.get(2)
        lng_raw = gps_ifd.get(4)
        if lat_raw is None or lng_raw is None:
            return None
        lat = _dms_to_decimal(lat_raw)
        lng = _dms_to_decimal(lng_raw)
        if lat is None or lng is None:
            return None

        lat_ref = _decode_ref(gps_ifd.get(1), "N")
        lng_ref = _decode_ref(gps_ifd.get(3), "E")
        if lat_ref == "S":
            lat = -abs(lat)
        if lng_ref == "W":
            lng = -abs(lng)

        if abs(lat) <= 90.0 and abs(lng) <= 180.0 and (lat != 0.0 or lng != 0.0):
            return round(lat, 6), round(lng, 6)
    except Exception:
        pass
    return None


def _make_thumbnail(img: Image.Image, dest_path: Path, max_dim: int = 768) -> Path:
    """Save an oriented JPEG thumbnail for Vision/Gemini analysis."""
    thumb = img.convert("RGB")
    thumb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    thumb.save(dest_path, format="JPEG", quality=85)
    return dest_path


_ISO6709_RE = re.compile(r"^([+-]\d+(?:\.\d+)?)([+-]\d+(?:\.\d+)?)")
_FFMPEG_TAG_RE = re.compile(r"^\s*([A-Za-z0-9_.-]+)\s*:\s*(.+?)\s*$")


def _parse_iso6709_location(raw: Optional[str]) -> Optional[tuple[float, float]]:
    """Parse ISO 6709 GPS string from QuickTime/MP4 metadata (e.g. '+43.0620+141.3540+025.00/')."""
    text = str(raw or "").strip()
    if not text:
        return None
    m = _ISO6709_RE.match(text)
    if not m:
        return None
    try:
        lat = float(m.group(1))
        lng = float(m.group(2))
    except ValueError:
        return None
    if math.isfinite(lat) and math.isfinite(lng) and abs(lat) <= 90.0 and abs(lng) <= 180.0 and (lat != 0.0 or lng != 0.0):
        return round(lat, 6), round(lng, 6)
    return None


def _parse_video_datetime(raw: Optional[str], tz_offset_hours: float = 9.0) -> Optional[datetime]:
    """
    Parse QuickTime/MP4 creation timestamp into naive local datetime matching photo EXIF DateTimeOriginal.
    - Explicit non-UTC offset (e.g. '2026-12-14T11:35:22+0900'): keeps recorded local wall-clock time.
    - UTC ('...Z' or '+00:00'): converts to trip local timezone using tz_offset_hours.
    """
    text = str(raw or "").strip()
    if not text or text.startswith("0000-00-00"):
        return None
    normalized = text
    if normalized.endswith("Z") or normalized.endswith("z"):
        normalized = normalized[:-1] + "+00:00"
    elif re.search(r"[+-]\d{4}$", normalized):
        normalized = normalized[:-2] + ":" + normalized[-2:]
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y:%m:%d %H:%M:%S"):
            try:
                return datetime.strptime(text[:19], fmt)
            except ValueError:
                continue
        return None
    if dt.tzinfo is not None:
        offset = dt.utcoffset()
        if offset == timedelta(0):
            local_tz = timezone(timedelta(hours=float(tz_offset_hours)))
            dt = dt.astimezone(local_tz)
        return dt.replace(tzinfo=None, microsecond=0)
    return dt.replace(microsecond=0)


def _extract_video_metadata(
    video_path: Path,
    tz_offset_hours: float = 9.0,
) -> tuple[Optional[tuple[float, float]], Optional[datetime]]:
    """
    Extract embedded GPS (ISO 6709) and capture datetime from .mov/.mp4 container tags
    via ffprobe (if installed) or bundled imageio-ffmpeg binary.
    """
    tags: dict[str, str] = {}
    ffprobe_exe = shutil.which("ffprobe")
    if ffprobe_exe:
        try:
            proc = subprocess.run(
                [ffprobe_exe, "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", str(video_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="ignore",
                timeout=8,
            )
            if proc.returncode == 0 and proc.stdout:
                data = json.loads(proc.stdout)
                for src in [data.get("format", {})] + list(data.get("streams") or []):
                    if isinstance(src, dict) and isinstance(src.get("tags"), dict):
                        for k, v in src["tags"].items():
                            kl = str(k).strip().lower()
                            if kl and kl not in tags and v:
                                tags[kl] = str(v).strip()
        except Exception:
            pass

    if not tags:
        ffmpeg_exe = shutil.which("ffmpeg")
        if not ffmpeg_exe:
            try:
                import imageio_ffmpeg

                ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception:
                ffmpeg_exe = None
        if ffmpeg_exe:
            try:
                proc = subprocess.run(
                    [ffmpeg_exe, "-hide_banner", "-i", str(video_path)],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="ignore",
                    timeout=8,
                )
                for line in (proc.stderr or "").splitlines():
                    m = _FFMPEG_TAG_RE.match(line)
                    if not m:
                        continue
                    kl = m.group(1).strip().lower()
                    val = m.group(2).strip()
                    if kl in (
                        "com.apple.quicktime.location.iso6709",
                        "location",
                        "location-eng",
                        "com.apple.quicktime.creationdate",
                        "creation_time",
                    ) and kl not in tags:
                        tags[kl] = val
            except Exception:
                pass

    coords: Optional[tuple[float, float]] = None
    for key in ("com.apple.quicktime.location.iso6709", "location", "location-eng", "©xyz"):
        if key in tags:
            coords = _parse_iso6709_location(tags[key])
            if coords is not None:
                break

    captured_at: Optional[datetime] = None
    for key in ("com.apple.quicktime.creationdate", "creation_time"):
        if key in tags:
            captured_at = _parse_video_datetime(tags[key], tz_offset_hours=tz_offset_hours)
            if captured_at is not None:
                break

    return coords, captured_at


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
        # Use decoded frame shape so rotated smartphone vertical videos report true orientation
        frame_h, frame_w = rgb.shape[:2]
        pil_img = Image.fromarray(rgb)
        _make_thumbnail(pil_img, thumb_path)
        return int(frame_w), int(frame_h), float(duration_sec), thumb_path
    finally:
        cap.release()


class LocalFolderSource(MediaSource):
    """Loads photos and short videos from a local directory."""

    def __init__(self, folder: Path, default_uploader: str = "Traveler", tz_offset_hours: float = 9.0) -> None:
        self.folder = Path(folder)
        self.default_uploader = default_uploader
        self.tz_offset_hours = float(tz_offset_hours)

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
                        exif_dt = _extract_exif_datetime(raw_img)
                        captured_at = exif_dt if exif_dt is not None else datetime.fromtimestamp(file_path.stat().st_mtime)
                        coords = _parse_exif_gps(raw_img)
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
                                lat=coords[0] if coords else None,
                                lng=coords[1] if coords else None,
                                has_exif_gps=coords is not None,
                                has_exif_captured_at=exif_dt is not None,
                                coord_source="exif" if coords is not None else "",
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
                video_coords, video_dt = _extract_video_metadata(file_path, tz_offset_hours=self.tz_offset_hours)
                captured_at = video_dt if video_dt is not None else datetime.fromtimestamp(file_path.stat().st_mtime)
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
                        lat=video_coords[0] if video_coords else None,
                        lng=video_coords[1] if video_coords else None,
                        has_exif_gps=video_coords is not None,
                        has_exif_captured_at=video_dt is not None,
                        coord_source="exif" if video_coords is not None else "",
                    )
                )

        items.sort(key=lambda m: m.captured_at or datetime.min)
        return items
