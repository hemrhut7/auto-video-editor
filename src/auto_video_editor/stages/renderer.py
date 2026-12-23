from __future__ import annotations

import io
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass
from moviepy import (
    AudioFileClip,
    CompositeAudioClip,
    CompositeVideoClip,
    ImageClip,
    VideoClip,
    VideoFileClip,
    concatenate_videoclips,
)
from moviepy.audio.fx import AudioFadeIn, AudioFadeOut, AudioLoop, MultiplyVolume
from moviepy.video.fx import FadeIn, FadeOut

from .geo_context import sanitize_location_label


def _parse_hex_rgb(hex_str: str, default: tuple[int, int, int]) -> tuple[int, int, int]:
    s = str(hex_str or "").strip().lstrip("#")
    if len(s) == 6:
        try:
            return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
        except ValueError:
            pass
    return default


def _blend_rgb(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    return (
        int(round(c1[0] * (1.0 - t) + c2[0] * t)),
        int(round(c1[1] * (1.0 - t) + c2[1] * t)),
        int(round(c1[2] * (1.0 - t) + c2[2] * t)),
    )


def _resolve_theme_palette(primary_hex: str = "", bg_hex: str = "") -> dict[str, tuple]:
    """Derive cohesive video overlay & card colors from the trip's themeColor / backgroundColor."""
    base_primary = _parse_hex_rgb(primary_hex, (46, 58, 86))
    base_bg = _parse_hex_rgb(bg_hex, (245, 240, 232))
    # Deep cinematic surface tinted by trip primary color
    deep_bg = _blend_rgb(base_primary, (12, 14, 20), 0.72)
    card_surface = _blend_rgb(base_primary, (18, 20, 28), 0.58)
    # Bright luminous accent derived from primary mixed toward warm light
    accent = _blend_rgb(base_primary, (255, 224, 152), 0.62)
    text_light = _blend_rgb(base_bg, (255, 255, 255), 0.78)
    return {
        "deep_bg": deep_bg,
        "card_surface_rgba": (*card_surface, 224),
        "pill_rgba": (*_blend_rgb(base_primary, (10, 12, 18), 0.68), 198),
        "accent_rgba": (*accent, 245),
        "accent_rgb": accent,
        "text_rgba": (*text_light, 252),
        "subtext_rgba": (*_blend_rgb(text_light, (185, 195, 210), 0.5), 225),
    }


def _load_font(font_path: Optional[Path], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if font_path and font_path.exists():
        try:
            return ImageFont.truetype(str(font_path), size=size)
        except Exception:
            pass
    return ImageFont.load_default()


def _prepare_portrait_canvas(
    img: Image.Image,
    target_w: int,
    target_h: int,
    focal_x: float,
    focal_y: float,
    overscan: float = 1.15,
) -> np.ndarray:
    """Resize and smart-crop a portrait/square image to overscanned canvas centered on focal point."""
    canvas_w = int(round(target_w * overscan))
    canvas_h = int(round(target_h * overscan))

    src_w, src_h = img.size
    scale = max(canvas_w / src_w, canvas_h / src_h)
    new_w = max(canvas_w, int(round(src_w * scale)))
    new_h = max(canvas_h, int(round(src_h * scale)))
    resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    cx = focal_x * new_w
    cy = focal_y * new_h
    left = int(round(min(max(cx - canvas_w / 2.0, 0.0), max(0.0, new_w - canvas_w))))
    top = int(round(min(max(cy - canvas_h / 2.0, 0.0), max(0.0, new_h - canvas_h))))
    cropped = resized.crop((left, top, left + canvas_w, top + canvas_h))
    return np.asarray(cropped, dtype=np.uint8)


def _prepare_landscape_canvas(
    img: Image.Image,
    target_w: int,
    target_h: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Create a blurred darkened vertical background and a fitted foreground
    for landscape photos so no subject is cropped out.
    """
    src_w, src_h = img.size
    bg_scale = max(target_w / src_w, target_h / src_h)
    bg_w = max(target_w, int(round(src_w * bg_scale)))
    bg_h = max(target_h, int(round(src_h * bg_scale)))
    bg = img.resize((bg_w, bg_h), Image.Resampling.BILINEAR)
    left = (bg_w - target_w) // 2
    top = (bg_h - target_h) // 2
    bg = bg.crop((left, top, left + target_w, top + target_h))
    bg = bg.filter(ImageFilter.GaussianBlur(radius=28))
    bg_arr = (np.asarray(bg, dtype=np.float32) * 0.52).astype(np.uint8)

    fg_scale = min((target_w * 0.96) / src_w, (target_h * 0.72) / src_h)
    fg_w = int(round(src_w * fg_scale))
    fg_h = int(round(src_h * fg_scale))
    fg = img.resize((fg_w, fg_h), Image.Resampling.LANCZOS)
    fg_arr = np.asarray(fg, dtype=np.uint8)
    return bg_arr, fg_arr


def _build_ken_burns_photo_clip(
    item: MediaItem,
    edl_clip: EDLClip,
    features: Optional[VisionFeatures],
    target_w: int,
    target_h: int,
) -> VideoClip:
    """Render a photo clip with smart vertical framing and smooth Ken Burns motion."""
    with Image.open(item.file_path) as raw_img:
        img = ImageOps.exif_transpose(raw_img).convert("RGB")

    dur = max(1.0, edl_clip.duration_sec)
    motion: MotionType = edl_clip.motion
    focal_x = features.focal_x if features else 0.5
    focal_y = features.focal_y if features else 0.5

    if item.is_landscape:
        bg_arr, fg_arr = _prepare_landscape_canvas(img, target_w, target_h)
        fg_h, fg_w = fg_arr.shape[:2]
        fg_pil = Image.fromarray(fg_arr)

        def make_landscape_frame(t: float) -> np.ndarray:
            progress = min(max(t / dur, 0.0), 1.0)
            zoom = 1.0 + 0.05 * progress if motion != "zoom_out" else 1.05 - 0.05 * progress
            zw = max(1, int(round(fg_w * zoom)))
            zh = max(1, int(round(fg_h * zoom)))
            scaled = fg_pil.resize((zw, zh), Image.Resampling.BILINEAR)
            frame = bg_arr.copy()

            # Center scaled foreground on frame
            x0 = (target_w - zw) // 2
            y0 = (target_h - zh) // 2
            sx0 = max(0, -x0)
            sy0 = max(0, -y0)
            dx0 = max(0, x0)
            dy0 = max(0, y0)
            copy_w = min(zw - sx0, target_w - dx0)
            copy_h = min(zh - sy0, target_h - dy0)
            if copy_w > 0 and copy_h > 0:
                scaled_arr = np.asarray(scaled, dtype=np.uint8)
                frame[dy0 : dy0 + copy_h, dx0 : dx0 + copy_w] = scaled_arr[
                    sy0 : sy0 + copy_h, sx0 : sx0 + copy_w
                ]
            return frame

        return VideoClip(make_landscape_frame, duration=dur)

    overscan = 1.14
    canvas = _prepare_portrait_canvas(img, target_w, target_h, focal_x, focal_y, overscan=overscan)
    ch, cw = canvas.shape[:2]
    max_dx = cw - target_w
    max_dy = ch - target_h

    def make_portrait_frame(t: float) -> np.ndarray:
        p = min(max(t / dur, 0.0), 1.0)
        if motion in ("zoom_in", "zoom_out"):
            q = (1.0 - p) if motion == "zoom_in" else p
            crop_w = int(round(target_w + max_dx * q))
            crop_h = int(round(target_h + max_dy * q))
            x = (cw - crop_w) // 2
            y = (ch - crop_h) // 2
        else:
            crop_w, crop_h = target_w, target_h
            y = max_dy // 2
            if motion == "pan_left":
                x = int(round(max_dx * (1.0 - p)))
            elif motion == "pan_right":
                x = int(round(max_dx * p))
            else:
                x = max_dx // 2

        patch = canvas[y : y + crop_h, x : x + crop_w]
        if crop_w != target_w or crop_h != target_h:
            return np.asarray(
                Image.fromarray(patch).resize((target_w, target_h), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
        return patch

    return VideoClip(make_portrait_frame, duration=dur)


def _parse_ffprobe_display_dimensions(probe_data: dict) -> Optional[tuple[int, int]]:
    """Compute true display (width, height) from ffprobe stream JSON, accounting for rotation and SAR."""
    streams = probe_data.get("streams") if isinstance(probe_data, dict) else None
    if not isinstance(streams, list) or not streams:
        return None
    st = streams[0]
    if not isinstance(st, dict):
        return None
    try:
        w = int(st.get("width") or 0)
        h = int(st.get("height") or 0)
    except (TypeError, ValueError):
        return None
    if w <= 0 or h <= 0:
        return None

    sar_raw = str(st.get("sample_aspect_ratio") or "").strip()
    if ":" in sar_raw:
        parts = sar_raw.split(":", 1)
        try:
            sar_num = float(parts[0])
            sar_den = float(parts[1])
            if sar_num > 0 and sar_den > 0:
                w = max(1, int(round(w * sar_num / sar_den)))
        except ValueError:
            pass

    rot_deg = 0
    tags = st.get("tags") if isinstance(st.get("tags"), dict) else {}
    if tags.get("rotate") is not None:
        try:
            rot_deg = int(round(float(tags["rotate"])))
        except (TypeError, ValueError):
            rot_deg = 0
    else:
        for sd in st.get("side_data_list") or []:
            if isinstance(sd, dict) and sd.get("rotation") is not None:
                try:
                    rot_deg = int(round(float(sd["rotation"])))
                    break
                except (TypeError, ValueError):
                    continue

    if abs(rot_deg) % 180 == 90:
        w, h = h, w
    return w, h


def _probe_video_display_dimensions(video_path: Path) -> Optional[tuple[int, int]]:
    """Run ffprobe to inspect display width/height including rotation metadata and SAR."""
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return None
    try:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,sample_aspect_ratio:stream_tags=rotate:side_data=rotation",
                "-of",
                "json",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            return None
        return _parse_ffprobe_display_dimensions(json.loads(proc.stdout))
    except Exception:
        return None


def _build_ffmpeg_video_filter(is_landscape: bool, target_w: int, target_h: int) -> str:
    """Build aspect-ratio-preserving ffmpeg filtergraph with setsar=1 for 1080x1920 vertical canvas."""
    w = int(target_w)
    h = int(target_h)
    if is_landscape:
        return (
            f"split=2[fg][bg];"
            f"[bg]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},"
            f"boxblur=16:2,eq=brightness=-0.18,setsar=1[bg2];"
            f"[fg]scale={w}:{h}:force_original_aspect_ratio=decrease,setsar=1[fg2];"
            f"[bg2][fg2]overlay=({w}-w)/2:({h}-h)/2,setsar=1"
        )
    return f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},setsar=1"


def _resolve_ffmpeg_bin() -> Optional[str]:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _normalize_video_subclip_with_ffmpeg(
    src_path: Path,
    start_sec: float,
    duration_sec: float,
    target_w: int,
    target_h: int,
    is_landscape: bool,
) -> Optional[Path]:
    """
    Use ffmpeg (with native auto-rotation and setsar=1) to pre-frame the short subclip
    into an exact target_w x target_h MP4 with rotate=0 so MoviePy never stretches rotated videos.
    """
    ffmpeg_bin = _resolve_ffmpeg_bin()
    if not ffmpeg_bin:
        return None
    vf = _build_ffmpeg_video_filter(is_landscape=is_landscape, target_w=target_w, target_h=target_h)
    tmp_file = tempfile.NamedTemporaryFile(prefix="norm_vid_", suffix=".mp4", delete=False)
    dst_path = Path(tmp_file.name)
    tmp_file.close()
    try:
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-ss",
                f"{max(0.0, float(start_sec)):.3f}",
                "-i",
                str(src_path),
                "-t",
                f"{max(0.1, float(duration_sec)):.3f}",
                "-vf",
                vf,
                "-metadata:s:v:0",
                "rotate=0",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-an",
                "-movflags",
                "+faststart",
                str(dst_path),
            ],
            capture_output=True,
            timeout=120,
            check=False,
        )
        if proc.returncode == 0 and dst_path.exists() and dst_path.stat().st_size > 1024:
            return dst_path
    except Exception:
        pass
    try:
        dst_path.unlink(missing_ok=True)
    except Exception:
        pass
    return None


def _frame_video_pil_preserving_aspect(
    pil_img: Image.Image,
    target_w: int,
    target_h: int,
    *,
    is_landscape: Optional[bool] = None,
) -> Image.Image:
    """Aspect-ratio-preserving fallback framing using Pillow on the true decoded frame dimensions."""
    src = pil_img.convert("RGB")
    sw, sh = src.size
    landscape = is_landscape if is_landscape is not None else ((sw / max(sh, 1)) > 1.15)
    if not landscape:
        return ImageOps.fit(src, (target_w, target_h), method=Image.Resampling.LANCZOS)

    bg = ImageOps.fit(src, (target_w, target_h), method=Image.Resampling.BILINEAR)
    bg = bg.filter(ImageFilter.GaussianBlur(radius=14))
    bg = ImageEnhance.Brightness(bg).enhance(0.45)
    fg = ImageOps.contain(src, (target_w, target_h), method=Image.Resampling.LANCZOS)
    ox = (target_w - fg.width) // 2
    oy = (target_h - fg.height) // 2
    bg.paste(fg, (ox, oy))
    return bg


class _TempFileCleaner:
    def __init__(self, path: Path) -> None:
        self._path = path

    def close(self) -> None:
        try:
            self._path.unlink(missing_ok=True)
        except Exception:
            pass


def _extract_duckable_audio(sub, target_dur: float, cleanup_clips: list) -> Optional[object]:
    if getattr(sub, "audio", None) is None:
        return None
    try:
        a_dur = min(target_dur, float(sub.audio.duration or target_dur))
        if a_dur > 0.05:
            fade_d = min(0.15, a_dur * 0.25)
            vid_audio = sub.audio.subclipped(0, a_dur).with_effects(
                [MultiplyVolume(0.85), AudioFadeIn(fade_d), AudioFadeOut(fade_d)]
            )
            cleanup_clips.append(vid_audio)
            return vid_audio
    except Exception:
        return None
    return None


def _build_video_subclip(
    item: MediaItem,
    edl_clip: EDLClip,
    target_w: int,
    target_h: int,
    cleanup_clips: list,
) -> tuple[VideoClip, Optional[object]]:
    """Trim and frame a video clip to 1080x1920 without aspect distortion (immune to rotation metadata)."""
    probed = _probe_video_display_dimensions(item.file_path)
    if probed is not None:
        disp_w, disp_h = probed
        is_landscape = (disp_w / max(disp_h, 1)) > 1.15
    else:
        is_landscape = item.is_landscape

    item_dur = float(item.duration_sec or 0.0)
    req_start = max(0.0, float(edl_clip.start_sec or 0.0))
    if item_dur > 0.5:
        req_start = min(req_start, max(0.0, item_dur - 0.5))
    req_dur = max(0.1, float(edl_clip.duration_sec or 3.0))

    norm_path = _normalize_video_subclip_with_ffmpeg(
        src_path=item.file_path,
        start_sec=req_start,
        duration_sec=req_dur,
        target_w=target_w,
        target_h=target_h,
        is_landscape=is_landscape,
    )
    if norm_path is not None:
        # Register cleaner BEFORE VideoFileClip so reversed(cleanup_clips) closes clip before unlinking file
        cleanup_clips.append(_TempFileCleaner(norm_path))
        norm_clip = VideoFileClip(str(norm_path), audio=False)
        cleanup_clips.append(norm_clip)
        actual_dur = round(max(0.1, min(req_dur, float(norm_clip.duration or req_dur))), 3)
        clean_clip = norm_clip.subclipped(0, actual_dur).without_audio().with_duration(actual_dur)
        cleanup_clips.append(clean_clip)
        return clean_clip, None

    # Fallback path when ffmpeg is unavailable: frame each decoded frame via Pillow using actual frame shape
    raw = VideoFileClip(str(item.file_path), audio=False)
    cleanup_clips.append(raw)
    raw_dur = max(0.1, float(raw.duration or 0.1))
    start = max(0.0, min(edl_clip.start_sec, max(0.0, raw_dur - 0.5)))
    end = min(raw_dur, start + edl_clip.duration_sec)
    if end <= start:
        start = 0.0
        end = raw_dur
    sub = raw.subclipped(start, end).without_audio()
    actual_dur = round(max(0.1, float(sub.duration or edl_clip.duration_sec)), 3)
    sub = sub.with_duration(actual_dur)

    def make_safe_frame(t: float) -> np.ndarray:
        frame = sub.get_frame(min(max(0.0, float(t)), max(0.0, actual_dur - 0.001)))
        pil_in = Image.fromarray(frame.astype(np.uint8))
        framed = _frame_video_pil_preserving_aspect(pil_in, target_w, target_h)
        return np.asarray(framed, dtype=np.uint8)

    safe_clip = VideoClip(make_safe_frame, duration=actual_dur)
    cleanup_clips.append(safe_clip)
    return safe_clip, None


def _wrap_text_lines(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
    max_lines: int = 2,
) -> list[str]:
    """Character-aware line wrapping for CJK/English strings."""
    lines: list[str] = []
    current = ""
    for ch in text.strip():
        candidate = current + ch
        bbox = draw.textbbox((0, 0), candidate, font=font)
        if bbox[2] - bbox[0] > max_width and current:
            lines.append(current)
            current = ch
            if len(lines) >= max_lines:
                break
        else:
            current = candidate
    if current and len(lines) < max_lines:
        lines.append(current)
    return lines[:max_lines]


def _make_title_overlay(
    title: str,
    subtitle: str,
    target_w: int,
    target_h: int,
    font_path: Optional[Path],
    duration: float = 2.4,
    palette: Optional[dict] = None,
) -> ImageClip:
    """Render an intro title + subtitle overlay using Pillow RGBA with safe wrapping."""
    pal = palette or _resolve_theme_palette()
    img = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    title_font = _load_font(font_path, 64)
    sub_font = _load_font(font_path, 36)
    max_w = target_w - 160

    title_lines = _wrap_text_lines(draw, title, title_font, max_w, max_lines=2)
    sub_lines = _wrap_text_lines(draw, subtitle, sub_font, max_w, max_lines=2) if subtitle else []

    band_h = 120 + len(title_lines) * 78 + len(sub_lines) * 48
    band_top = (target_h - band_h) // 2
    draw.rounded_rectangle(
        [(60, band_top), (target_w - 60, band_top + band_h)],
        radius=28,
        fill=pal["pill_rgba"],
        outline=pal["accent_rgba"],
        width=2,
    )

    y = band_top + 52
    for ln in title_lines:
        bb = draw.textbbox((0, 0), ln, font=title_font)
        draw.text(((target_w - (bb[2] - bb[0])) // 2, y), ln, font=title_font, fill=pal["text_rgba"])
        y += 78

    if sub_lines:
        y += 10
        for ln in sub_lines:
            bb = draw.textbbox((0, 0), ln, font=sub_font)
            draw.text(((target_w - (bb[2] - bb[0])) // 2, y), ln, font=sub_font, fill=pal["subtext_rgba"])
            y += 48

    return (
        ImageClip(np.asarray(img, dtype=np.uint8))
        .with_duration(duration)
        .with_effects([FadeIn(0.35), FadeOut(0.45)])
    )


def _make_landmark_badge(
    landmark: str,
    target_w: int,
    font_path: Optional[Path],
    duration: float,
    start_time: float,
    palette: Optional[dict] = None,
) -> ImageClip:
    """Render a minimal corner pill badge with a vector dot marker (no emoji tofu)."""
    pal = palette or _resolve_theme_palette()
    font = _load_font(font_path, 34)
    label_text = landmark.strip()
    dummy = Image.new("RGBA", (10, 10))
    d = ImageDraw.Draw(dummy)
    bbox = d.textbbox((0, 0), label_text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]

    pad_x, pad_y = 26, 16
    dot_space = 26
    box_w = min(target_w - 96, tw + pad_x * 2 + dot_space)
    box_h = th + pad_y * 2
    img = Image.new("RGBA", (box_w, box_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([(0, 0), (box_w - 1, box_h - 1)], radius=24, fill=pal["pill_rgba"])
    dot_r = 6
    dot_cy = box_h // 2
    dot_cx = pad_x + dot_r
    draw.ellipse([(dot_cx - dot_r, dot_cy - dot_r), (dot_cx + dot_r, dot_cy + dot_r)], fill=pal["accent_rgba"])
    draw.text((pad_x + dot_space, pad_y - 2), label_text, font=font, fill=pal["text_rgba"])

    return (
        ImageClip(np.asarray(img, dtype=np.uint8))
        .with_start(start_time)
        .with_duration(duration)
        .with_position((48, 120))
        .with_effects([FadeIn(0.25), FadeOut(0.25)])
    )


def _make_award_badge(
    award_text: str,
    target_w: int,
    font_path: Optional[Path],
    duration: float,
    start_time: float,
    palette: Optional[dict] = None,
) -> ImageClip:
    """Render a theme-coordinated mission award pill badge at top-right."""
    pal = palette or _resolve_theme_palette()
    font = _load_font(font_path, 30)
    label_text = award_text.strip()
    dummy = Image.new("RGBA", (10, 10))
    d = ImageDraw.Draw(dummy)
    bbox = d.textbbox((0, 0), label_text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]

    pad_x, pad_y = 24, 14
    box_w = min(target_w - 96, tw + pad_x * 2)
    box_h = th + pad_y * 2
    img = Image.new("RGBA", (box_w, box_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle(
        [(0, 0), (box_w - 1, box_h - 1)],
        radius=22,
        fill=pal["pill_rgba"],
        outline=pal["accent_rgba"],
        width=2,
    )
    draw.text((pad_x, pad_y - 2), label_text, font=font, fill=pal["accent_rgba"])

    pos_x = max(48, target_w - 48 - box_w)
    return (
        ImageClip(np.asarray(img, dtype=np.uint8))
        .with_start(start_time)
        .with_duration(duration)
        .with_position((pos_x, 196))
        .with_effects([FadeIn(0.25), FadeOut(0.25)])
    )


def _cover_resize_blurred(img_path: Path, target_w: int, target_h: int, darken: float = 0.42) -> Image.Image:
    with Image.open(img_path) as raw:
        im = ImageOps.exif_transpose(raw).convert("RGB")
    sw, sh = im.size
    scale = max(target_w / max(sw, 1), target_h / max(sh, 1))
    nw, nh = max(target_w, int(round(sw * scale))), max(target_h, int(round(sh * scale)))
    im = im.resize((nw, nh), Image.Resampling.LANCZOS)
    left = (nw - target_w) // 2
    top = (nh - target_h) // 2
    im = im.crop((left, top, left + target_w, top + target_h))
    im = im.filter(ImageFilter.GaussianBlur(radius=14))
    arr = (np.asarray(im, dtype=np.float32) * darken).astype(np.uint8)
    return Image.fromarray(arr)


def _make_story_card_clip(
    card: StoryCard,
    target_w: int,
    target_h: int,
    font_path: Optional[Path],
    palette: Optional[dict] = None,
) -> VideoClip:
    """Render a standalone 1080x1920 memory card (multi-quote or menu-photo card) with NO corner tag and NO speaker names."""
    pal = palette or _resolve_theme_palette()
    is_menu = card.card_type == "menu"

    if is_menu and card.background_image_path and Path(card.background_image_path).is_file():
        try:
            img = _cover_resize_blurred(Path(card.background_image_path), target_w, target_h, darken=0.45)
        except Exception:
            img = Image.new("RGB", (target_w, target_h), pal["deep_bg"])
    else:
        img = Image.new("RGB", (target_w, target_h), pal["deep_bg"])

    overlay = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    head_font = _load_font(font_path, 50)
    body_font = _load_font(font_path, 40)
    sub_font = _load_font(font_path, 30)

    card_margin_x = 76
    inner_pad_x = 56
    max_text_w = target_w - (card_margin_x + inner_pad_x) * 2

    if not is_menu:
        # Multi-quote memory card (>= 3 text-only quotes, no heading, no speaker names, no tag)
        quote_items = [str(x).strip() for x in (card.items or []) if str(x).strip()]
        if not quote_items and card.body:
            quote_items = [ln.strip() for ln in card.body.splitlines() if ln.strip()]
        wrapped_blocks = [
            _wrap_text_lines(draw, f"「{q}」", body_font, max_text_w, max_lines=2)
            for q in quote_items[:5]
        ]
        block_gap = 34
        line_h = 56
        content_h = sum(len(b) * line_h for b in wrapped_blocks) + max(0, len(wrapped_blocks) - 1) * block_gap
        card_h = min(target_h - 280, content_h + 128)
        card_top = (target_h - card_h) // 2
        draw.rounded_rectangle(
            [(card_margin_x, card_top), (target_w - card_margin_x, card_top + card_h)],
            radius=34,
            fill=pal["card_surface_rgba"],
            outline=pal["accent_rgba"],
            width=3,
        )
        y = card_top + 64
        for idx_b, block in enumerate(wrapped_blocks):
            for ln in block:
                draw.text((card_margin_x + inner_pad_x, y), ln, font=body_font, fill=pal["text_rgba"])
                y += line_h
            if idx_b < len(wrapped_blocks) - 1:
                y += block_gap // 2
                draw.line(
                    [(card_margin_x + inner_pad_x, y), (target_w - card_margin_x - inner_pad_x, y)],
                    fill=(pal["accent_rgb"][0], pal["accent_rgb"][1], pal["accent_rgb"][2], 70),
                    width=2,
                )
                y += block_gap // 2
    else:
        # Menu highlight card over blurred menu photo (no top-left tag)
        head_lines = _wrap_text_lines(draw, card.heading or "美食精選", head_font, max_text_w, max_lines=2)
        body_lines = _wrap_text_lines(draw, card.body, body_font, max_text_w, max_lines=5)
        sub_lines = _wrap_text_lines(draw, card.subtext, sub_font, max_text_w, max_lines=2) if card.subtext else []
        content_h = len(head_lines) * 64 + 28 + len(body_lines) * 56 + (24 + len(sub_lines) * 42 if sub_lines else 0)
        card_h = min(target_h - 320, content_h + 120)
        card_top = (target_h - card_h) // 2
        draw.rounded_rectangle(
            [(card_margin_x, card_top), (target_w - card_margin_x, card_top + card_h)],
            radius=34,
            fill=(pal["card_surface_rgba"][0], pal["card_surface_rgba"][1], pal["card_surface_rgba"][2], 205),
            outline=pal["accent_rgba"],
            width=3,
        )
        y = card_top + 58
        for ln in head_lines:
            draw.text((card_margin_x + inner_pad_x, y), ln, font=head_font, fill=pal["accent_rgba"])
            y += 64
        y += 22
        for ln in body_lines:
            draw.text((card_margin_x + inner_pad_x, y), ln, font=body_font, fill=pal["text_rgba"])
            y += 56
        if sub_lines:
            y += 20
            for ln in sub_lines:
                draw.text((card_margin_x + inner_pad_x, y), ln, font=sub_font, fill=pal["subtext_rgba"])
                y += 42

    composed = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    dur = max(2.0, float(card.duration_sec or 2.6))
    return (
        ImageClip(np.asarray(composed, dtype=np.uint8))
        .with_duration(dur)
        .with_effects([FadeIn(0.3), FadeOut(0.3)])
    )


_TILE_SIZE = 256
_OSM_TILE_URLS = (
    "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
)


def _lat_lng_to_world_px(lat: float, lng: float, zoom: int) -> tuple[float, float]:
    world_px = _TILE_SIZE * (2 ** zoom)
    wx = ((lng + 180.0) / 360.0) * world_px
    sin_lat = min(max(math.sin(math.radians(lat)), -0.9999), 0.9999)
    wy = (0.5 - math.log((1.0 + sin_lat) / (1.0 - sin_lat)) / (4.0 * math.pi)) * world_px
    return wx, wy


def _fetch_tile_image(z: int, x: int, y: int, cache_dir: Optional[Path]) -> Optional[Image.Image]:
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"osm_{z}_{x}_{y}.png"
        if cache_file.is_file():
            try:
                with Image.open(cache_file) as im:
                    return im.convert("RGB").resize((_TILE_SIZE, _TILE_SIZE), Image.Resampling.LANCZOS)
            except Exception:
                pass
    for tmpl in _OSM_TILE_URLS:
        url = tmpl.format(z=z, x=x, y=y)
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "auto-video-editor/0.3 (https://github.com/hemrhut7/auto-video-editor)"},
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                raw_bytes = resp.read()
            if cache_dir is not None:
                (cache_dir / f"osm_{z}_{x}_{y}.png").write_bytes(raw_bytes)
            with Image.open(io.BytesIO(raw_bytes)) as im:
                return im.convert("RGB").resize((_TILE_SIZE, _TILE_SIZE), Image.Resampling.LANCZOS)
        except Exception:
            continue
    return None


def _build_offline_grid_canvas(canvas_w: int, canvas_h: int, palette: dict) -> Image.Image:
    base = Image.new("RGB", (canvas_w, canvas_h), palette["deep_bg"])
    draw = ImageDraw.Draw(base, "RGBA")
    accent = palette["accent_rgb"]
    grid_rgba = (*accent, 34)
    step = 140
    for gx in range(0, canvas_w, step):
        draw.line([(gx, 0), (gx, canvas_h)], fill=grid_rgba, width=2)
    for gy in range(0, canvas_h, step):
        draw.line([(0, gy), (canvas_w, gy)], fill=grid_rgba, width=2)
    return base


def _render_map_canvas(
    points: list[tuple[float, float]],
    canvas_w: int,
    canvas_h: int,
    palette: dict,
    *,
    tile_source: str = "osm",
    cache_dir: Optional[Path] = None,
    handdrawn_map_path: Optional[Path] = None,
    handdrawn_bounds: Optional[dict[str, float]] = None,
) -> tuple[Image.Image, Callable[[float, float], tuple[float, float]]]:
    """Render map background canvas (OSM/Carto tiles, handdrawn map, or clean offline grid) + geo->px projector."""
    pts = points or [(0.0, 0.0)]
    if tile_source == "handdrawn" and handdrawn_map_path and Path(handdrawn_map_path).is_file() and handdrawn_bounds:
        with Image.open(handdrawn_map_path) as raw_map:
            map_img = raw_map.convert("RGB")
        mw, mh = map_img.size
        west, east = float(handdrawn_bounds["west"]), float(handdrawn_bounds["east"])
        south, north = float(handdrawn_bounds["south"]), float(handdrawn_bounds["north"])
        lon_span = max(east - west, 1e-6)
        lat_span = max(north - south, 1e-6)

        def _hd_px(lat: float, lng: float) -> tuple[float, float]:
            px = ((lng - west) / lon_span) * mw
            py = ((north - lat) / lat_span) * mh
            return (min(max(px, 0.0), mw - 1.0), min(max(py, 0.0), mh - 1.0))

        m_pts = [_hd_px(lat, lng) for lat, lng in pts]
        xs, ys = [p[0] for p in m_pts], [p[1] for p in m_pts]
        aspect = canvas_w / max(canvas_h, 1)
        crop_w = max((max(xs) - min(xs)) * 2.0, mw * 0.38)
        crop_h = max((max(ys) - min(ys)) * 2.0, crop_w / aspect)
        crop_w = min(float(mw), max(crop_w, crop_h * aspect))
        crop_h = min(float(mh), max(crop_h, crop_w / aspect))
        cx, cy = (min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0
        left = min(max(cx - crop_w / 2.0, 0.0), max(0.0, mw - crop_w))
        top = min(max(cy - crop_h / 2.0, 0.0), max(0.0, mh - crop_h))
        cropped = map_img.crop((int(left), int(top), int(left + crop_w), int(top + crop_h)))
        canvas = cropped.resize((canvas_w, canvas_h), Image.Resampling.LANCZOS)
        sx, sy = canvas_w / max(crop_w, 1.0), canvas_h / max(crop_h, 1.0)
        return canvas, (lambda lat, lng: ((_hd_px(lat, lng)[0] - left) * sx, (_hd_px(lat, lng)[1] - top) * sy))

    chosen_z = 9
    for z in range(15, 5, -1):
        wpts = [_lat_lng_to_world_px(lat, lng, z) for lat, lng in pts]
        wxs, wys = [p[0] for p in wpts], [p[1] for p in wpts]
        if (max(wxs) - min(wxs)) <= canvas_w * 0.72 and (max(wys) - min(wys)) <= canvas_h * 0.62:
            chosen_z = z
            break

    wpts = [_lat_lng_to_world_px(lat, lng, chosen_z) for lat, lng in pts]
    wxs, wys = [p[0] for p in wpts], [p[1] for p in wpts]
    center_wx = (min(wxs) + max(wxs)) / 2.0
    center_wy = (min(wys) + max(wys)) / 2.0
    origin_wx = center_wx - canvas_w / 2.0
    origin_wy = center_wy - canvas_h / 2.0

    def _merc_project(lat: float, lng: float) -> tuple[float, float]:
        wx, wy = _lat_lng_to_world_px(lat, lng, chosen_z)
        return (wx - origin_wx, wy - origin_wy)

    if tile_source == "osm":
        canvas = Image.new("RGB", (canvas_w, canvas_h), (232, 236, 240))
        tx_min = math.floor(origin_wx / _TILE_SIZE)
        tx_max = math.floor((origin_wx + canvas_w - 1) / _TILE_SIZE)
        ty_min = math.floor(origin_wy / _TILE_SIZE)
        ty_max = math.floor((origin_wy + canvas_h - 1) / _TILE_SIZE)
        n_tiles = 2 ** chosen_z
        tile_coords = [
            (tx, tx % n_tiles, ty)
            for tx in range(tx_min, tx_max + 1)
            for ty in range(ty_min, ty_max + 1)
            if 0 <= ty < n_tiles
        ]
        tiles_ok = 0
        with ThreadPoolExecutor(max_workers=6) as pool:
            fetched = list(pool.map(lambda c: _fetch_tile_image(chosen_z, c[1], c[2], cache_dir), tile_coords))
        for (tx, _wrapped_tx, ty), tile_im in zip(tile_coords, fetched):
            if tile_im is not None:
                paste_x = int(round(tx * _TILE_SIZE - origin_wx))
                paste_y = int(round(ty * _TILE_SIZE - origin_wy))
                canvas.paste(tile_im, (paste_x, paste_y))
                tiles_ok += 1
        if tiles_ok > 0:
            return canvas, _merc_project
        if handdrawn_map_path and Path(handdrawn_map_path).is_file() and handdrawn_bounds:
            return _render_map_canvas(
                pts,
                canvas_w,
                canvas_h,
                palette,
                tile_source="handdrawn",
                handdrawn_map_path=handdrawn_map_path,
                handdrawn_bounds=handdrawn_bounds,
            )

    return _build_offline_grid_canvas(canvas_w, canvas_h, palette), _merc_project


def _apply_japanese_map_grade(canvas: Image.Image) -> Image.Image:
    """Apply soft Japanese-magazine color grading (low saturation, warm ivory tint, soft vignette)."""
    graded = ImageEnhance.Color(canvas).enhance(0.58)
    graded = ImageEnhance.Contrast(graded).enhance(1.04)
    arr = np.asarray(graded, dtype=np.float32)
    # Gentle warm-ivory paper wash (~12%)
    warm = np.array([248.0, 241.0, 228.0], dtype=np.float32)
    arr = arr * 0.88 + warm * 0.12
    # Soft radial vignette (edges gently dimmed to ~0.84)
    h, w = arr.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    nx = (xx - w * 0.5) / max(w * 0.5, 1.0)
    ny = (yy - h * 0.5) / max(h * 0.5, 1.0)
    r2 = np.clip((nx * nx + ny * ny) * 0.5, 0.0, 1.0)
    vignette = 1.0 - 0.16 * (r2 ** 1.4)
    arr = np.clip(arr * vignette[..., None], 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(arr)


def _sample_arc_points(
    p1: tuple[float, float],
    p2: tuple[float, float],
    steps: int = 48,
    bend: float = 0.14,
) -> list[tuple[float, float]]:
    """Sample a gentle upward-curving quadratic Bezier arc between p1 and p2."""
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-3:
        return [p1, p2]
    nx, ny = -dy / dist, dx / dist
    if ny > 0 or (abs(ny) < 1e-6 and nx > 0):
        nx, ny = -nx, -ny
    cx = (p1[0] + p2[0]) * 0.5 + nx * dist * bend
    cy = (p1[1] + p2[1]) * 0.5 + ny * dist * bend
    pts: list[tuple[float, float]] = []
    for i in range(steps + 1):
        u = i / steps
        inv = 1.0 - u
        x = inv * inv * p1[0] + 2.0 * inv * u * cx + u * u * p2[0]
        y = inv * inv * p1[1] + 2.0 * inv * u * cy + u * u * p2[1]
        pts.append((x, y))
    return pts


def _slice_polyline(pts: list[tuple[float, float]], prog: float) -> list[tuple[float, float]]:
    """Slice a sampled polyline continuously at fraction prog in [0, 1]."""
    if len(pts) < 2 or prog <= 0.0:
        return [pts[0]]
    if prog >= 1.0:
        return list(pts)
    f = prog * (len(pts) - 1)
    idx = min(int(f), len(pts) - 2)
    frac = f - idx
    ax, ay = pts[idx]
    bx, by = pts[idx + 1]
    head = (ax + (bx - ax) * frac, ay + (by - ay) * frac)
    return pts[: idx + 1] + [head]


def _draw_dashed_polyline(
    draw: ImageDraw.ImageDraw,
    pts: list[tuple[float, float]],
    *,
    fill: tuple[int, int, int, int],
    width: int,
    dash_len: float = 24.0,
    gap_len: float = 16.0,
) -> None:
    """Draw evenly spaced dashes along an arbitrary polyline/curve."""
    if len(pts) < 2:
        return
    period = dash_len + gap_len
    acc = 0.0
    for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
        seg_len = math.hypot(bx - ax, by - ay)
        if seg_len < 1e-4:
            continue
        pos = 0.0
        while pos < seg_len:
            phase = (acc + pos) % period
            if phase < dash_len:
                step = min(dash_len - phase, seg_len - pos)
                t0 = pos / seg_len
                t1 = (pos + step) / seg_len
                draw.line(
                    [(ax + (bx - ax) * t0, ay + (by - ay) * t0), (ax + (bx - ax) * t1, ay + (by - ay) * t1)],
                    fill=fill,
                    width=width,
                )
            else:
                step = min(period - phase, seg_len - pos)
            pos += max(step, 1e-3)
        acc += seg_len


def _draw_map_pin_label(
    draw: ImageDraw.ImageDraw,
    pt: tuple[float, float],
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    border_rgb: tuple[int, int, int],
    *,
    align_above: bool = True,
    alpha_scale: float = 1.0,
    canvas_w: int = 1600,
    canvas_h: int = 3000,
) -> None:
    """Draw a sleek frosted-cream pin label pill next to a route endpoint."""
    if not text or alpha_scale <= 0.02:
        return
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    pad_x, pad_y = 18, 10
    bw, bh = tw + pad_x * 2, th + pad_y * 2
    bx = min(max(pt[0] - bw / 2.0, 24.0), max(24.0, canvas_w - bw - 24.0))
    raw_by = (pt[1] - bh - 26.0) if align_above else (pt[1] + 26.0)
    by = min(max(raw_by, 24.0), max(24.0, canvas_h - bh - 24.0))
    fill_a = int(round(234 * alpha_scale))
    edge_a = int(round(190 * alpha_scale))
    txt_a = int(round(248 * alpha_scale))
    draw.rounded_rectangle(
        [(bx, by), (bx + bw, by + bh)],
        radius=16,
        fill=(252, 249, 242, fill_a),
        outline=(*border_rgb, edge_a),
        width=2,
    )
    draw.text((bx + pad_x, by + pad_y - 2), text, font=font, fill=(38, 42, 52, txt_a))


def _make_map_transition_clip(
    transition: MapTransition,
    handdrawn_map_path: Optional[Path] = None,
    bounds: Optional[dict[str, float]] = None,
    target_w: int = 1080,
    target_h: int = 1920,
    font_path: Optional[Path] = None,
    palette: Optional[dict] = None,
    *,
    map_tile_source: str = "osm",
    map_tile_cache_dir: Optional[Path] = None,
    route_style: str = "arc",
) -> VideoClip:
    """Render a Japanese-magazine toned map transition with curved route, ripple pulse, and smooth zoom-in."""
    pal = palette or _resolve_theme_palette()
    oversample = 1.60
    base_w = int(round(target_w * oversample))
    base_h = int(round(target_h * oversample))

    active_points: list[tuple[float, float]] = [
        (transition.from_lat, transition.from_lng),
        (transition.to_lat, transition.to_lng),
    ]

    # Frame zoom & center strictly on the active segment so distant history legs never zoom the map out.
    base_canvas, project_fn = _render_map_canvas(
        active_points,
        base_w,
        base_h,
        pal,
        tile_source=map_tile_source,
        cache_dir=map_tile_cache_dir,
        handdrawn_map_path=handdrawn_map_path,
        handdrawn_bounds=bounds,
    )

    if map_tile_source == "osm":
        base_canvas = _apply_japanese_map_grade(base_canvas)

    static_oversampled = base_canvas.convert("RGBA")

    # Draw previous cumulative path segments as subtle muted dashed arcs (skipping far off-screen legs)
    if transition.previous_segments:
        prev_draw = ImageDraw.Draw(static_oversampled, "RGBA")
        margin = max(base_w, base_h) * 1.5
        for seg in transition.previous_segments:
            if len(seg) < 4:
                continue
            sp1 = project_fn(float(seg[0]), float(seg[1]))
            sp2 = project_fn(float(seg[2]), float(seg[3]))
            in1 = (-margin <= sp1[0] <= base_w + margin) and (-margin <= sp1[1] <= base_h + margin)
            in2 = (-margin <= sp2[0] <= base_w + margin) and (-margin <= sp2[1] <= base_h + margin)
            if not (in1 or in2):
                continue
            prev_arc = _sample_arc_points(sp1, sp2, steps=36, bend=0.14)
            _draw_dashed_polyline(prev_draw, prev_arc, fill=(96, 102, 114, 155), width=5, dash_len=14.0, gap_len=12.0)
            prev_draw.ellipse([(sp1[0] - 7, sp1[1] - 7), (sp1[0] + 7, sp1[1] + 7)], fill=(96, 102, 114, 195))
            prev_draw.ellipse([(sp2[0] - 7, sp2[1] - 7), (sp2[0] + 7, sp2[1] + 7)], fill=(96, 102, 114, 195))

    p1 = project_fn(transition.from_lat, transition.from_lng)
    p2 = project_fn(transition.to_lat, transition.to_lng)
    arc_pts = _sample_arc_points(p1, p2, steps=48, bend=0.14)

    # Clean bottom distance pill in frosted Japanese cream style
    from_lbl = sanitize_location_label(transition.from_label)
    to_lbl = sanitize_location_label(transition.to_label)
    dist_str = f"{transition.distance_km:.0f} km" if transition.distance_km >= 10 else f"{transition.distance_km:.1f} km"
    if from_lbl and to_lbl and from_lbl != to_lbl:
        route_text = f"{from_lbl} → {to_lbl} · {dist_str}"
    elif to_lbl:
        route_text = f"{to_lbl} · {dist_str}"
    elif from_lbl:
        route_text = f"{from_lbl} · {dist_str}"
    else:
        route_text = dist_str

    active_rgb = _blend_rgb(pal["accent_rgb"], (198, 86, 68), 0.72)

    pill_overlay = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))
    pdraw = ImageDraw.Draw(pill_overlay)
    label_font = _load_font(font_path, 34)
    pin_font = _load_font(font_path, 30)
    bb = pdraw.textbbox((0, 0), route_text, font=label_font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    pad_x, pad_y = 36, 18
    box_w = min(target_w - 80, tw + pad_x * 2)
    box_h = th + pad_y * 2
    bx = (target_w - box_w) // 2
    by = target_h - 240 - box_h
    pdraw.rounded_rectangle(
        [(bx, by), (bx + box_w, by + box_h)],
        radius=26,
        fill=(252, 249, 242, 224),
        outline=(*active_rgb, 175),
        width=2,
    )
    pdraw.text((bx + max(pad_x, (box_w - tw) // 2), by + pad_y - 2), route_text, font=label_font, fill=(38, 42, 52, 248))

    dur = max(1.2, float(transition.duration_sec or 2.2))
    target_cx = p1[0] * 0.35 + p2[0] * 0.65
    target_cy = p1[1] * 0.35 + p2[1] * 0.65
    from_above = p1[1] < p2[1]

    def _make_frame(t: float) -> np.ndarray:
        raw_p = min(max((t - 0.15) / max(dur - 0.35, 0.2), 0.0), 1.0)
        prog = 0.5 - 0.5 * math.cos(math.pi * raw_p)
        frame = static_oversampled.copy()
        draw = ImageDraw.Draw(frame, "RGBA")

        active_slice = _slice_polyline(arc_pts, prog)
        cur_x, cur_y = active_slice[-1]

        # Faint dashed preview arc + active curved route (solid arc or dashed footprint trail)
        _draw_dashed_polyline(draw, arc_pts, fill=(*active_rgb, 72), width=5, dash_len=14.0, gap_len=12.0)
        if len(active_slice) >= 2:
            if route_style == "dashed_trail":
                _draw_dashed_polyline(draw, active_slice, fill=(255, 255, 255, 232), width=15, dash_len=24.0, gap_len=16.0)
                _draw_dashed_polyline(draw, active_slice, fill=(*active_rgb, 246), width=9, dash_len=24.0, gap_len=16.0)
            else:
                draw.line(active_slice, fill=(255, 255, 255, 232), width=15, joint="curve")
                draw.line(active_slice, fill=(*active_rgb, 246), width=9, joint="curve")

        # Expanding ripple pulse at destination when arriving
        if prog > 0.78:
            rip_t = (prog - 0.78) / 0.22
            rip_r = int(round(18 + 38 * rip_t))
            rip_a = int(round(190 * (1.0 - rip_t)))
            draw.ellipse([(p2[0] - rip_r, p2[1] - rip_r), (p2[0] + rip_r, p2[1] + rip_r)], outline=(*active_rgb, rip_a), width=4)

        draw.ellipse([(p1[0] - 13, p1[1] - 13), (p1[0] + 13, p1[1] + 13)], fill=(252, 249, 242, 250), outline=(*active_rgb, 245), width=4)
        end_r = 17 if prog >= 0.95 else 12
        draw.ellipse([(p2[0] - end_r, p2[1] - end_r), (p2[0] + end_r, p2[1] + end_r)], fill=(*active_rgb, 246), outline=(252, 249, 242, 252), width=4)
        draw.ellipse([(cur_x - 20, cur_y - 20), (cur_x + 20, cur_y + 20)], fill=(*active_rgb, 95))
        draw.ellipse([(cur_x - 10, cur_y - 10), (cur_x + 10, cur_y + 10)], fill=(255, 255, 255, 255))

        # On-map frosted place pin tags
        if from_lbl:
            _draw_map_pin_label(draw, p1, from_lbl, pin_font, active_rgb, align_above=not from_above, alpha_scale=1.0, canvas_w=base_w, canvas_h=base_h)
        if to_lbl and to_lbl != from_lbl:
            to_alpha = min(max((prog - 0.25) / 0.45, 0.35), 1.0)
            _draw_map_pin_label(draw, p2, to_lbl, pin_font, active_rgb, align_above=not from_above, alpha_scale=to_alpha, canvas_w=base_w, canvas_h=base_h)

        # Smooth zoom-in toward active segment / destination
        zoom = 1.0 + 0.42 * prog
        win_w = min(float(base_w), max(float(target_w), base_w / zoom))
        win_h = min(float(base_h), max(float(target_h), base_h / zoom))
        view_cx = (base_w / 2.0) * (1.0 - prog) + target_cx * prog
        view_cy = (base_h / 2.0) * (1.0 - prog) + target_cy * prog
        left = min(max(view_cx - win_w / 2.0, 0.0), max(0.0, base_w - win_w))
        top = min(max(view_cy - win_h / 2.0, 0.0), max(0.0, base_h - win_h))

        cropped = frame.crop((int(round(left)), int(round(top)), int(round(left + win_w)), int(round(top + win_h))))
        resized = cropped.resize((target_w, target_h), Image.Resampling.BILINEAR)
        composed = Image.alpha_composite(resized, pill_overlay).convert("RGB")
        return np.asarray(composed, dtype=np.uint8)

    return (
        VideoClip(_make_frame, duration=dur)
        .with_effects([FadeIn(0.25), FadeOut(0.25)])
    )


def _make_caption_overlay(
    caption_text: str,
    target_w: int,
    target_h: int,
    font_path: Optional[Path],
    duration: float,
    start_time: float,
    palette: Optional[dict] = None,
) -> ImageClip:
    """Render a sleek bottom quote caption bar using Pillow RGBA."""
    pal = palette or _resolve_theme_palette()
    font = _load_font(font_path, 38)
    max_text_w = target_w - 160
    dummy = Image.new("RGBA", (10, 10))
    d = ImageDraw.Draw(dummy)
    lines = _wrap_text_lines(d, caption_text, font, max_text_w, max_lines=3)

    line_heights = []
    line_widths = []
    for ln in lines:
        bb = d.textbbox((0, 0), ln, font=font)
        line_widths.append(bb[2] - bb[0])
        line_heights.append(bb[3] - bb[1])

    pad_x, pad_y = 34, 18
    line_gap = 10
    box_w = min(target_w - 96, max(line_widths, default=0) + pad_x * 2)
    box_h = sum(line_heights) + max(0, len(lines) - 1) * line_gap + pad_y * 2

    img = Image.new("RGBA", (box_w, box_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([(0, 0), (box_w - 1, box_h - 1)], radius=22, fill=pal["pill_rgba"], outline=pal["accent_rgba"], width=1)

    y = pad_y - 2
    for ln, lw, lh in zip(lines, line_widths, line_heights):
        x = (box_w - lw) // 2
        draw.text((x, y), ln, font=font, fill=pal["text_rgba"])
        y += lh + line_gap

    pos_x = (target_w - box_w) // 2
    pos_y = max(target_h // 2, target_h - 420 - box_h // 2)

    return (
        ImageClip(np.asarray(img, dtype=np.uint8))
        .with_start(start_time)
        .with_duration(duration)
        .with_position((pos_x, pos_y))
        .with_effects([FadeIn(0.25), FadeOut(0.25)])
    )


def _make_outro_overlay(
    credits: list[str],
    music_credit: str,
    target_w: int,
    target_h: int,
    font_path: Optional[Path],
    start_time: float,
    duration: float = 2.0,
) -> ImageClip:
    """Render an outro credits + BGM copyright attribution overlay."""
    img = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    header_font = _load_font(font_path, 38)
    body_font = _load_font(font_path, 30)
    music_font = _load_font(font_path, 24)
    max_w = target_w - 120

    credit_line = " • ".join(credits) if credits else "Travelers"
    credit_lines = _wrap_text_lines(draw, credit_line, body_font, max_w, max_lines=2)
    music_lines = (
        _wrap_text_lines(draw, music_credit, music_font, max_w, max_lines=2) if music_credit else []
    )

    band_h = 150 + len(credit_lines) * 42 + (len(music_lines) * 34 + 24 if music_lines else 0)
    band_top = target_h - band_h
    draw.rectangle([(0, band_top), (target_w, target_h)], fill=(8, 10, 15, 200))

    y = band_top + 36
    header = "Captured By"
    hb = draw.textbbox((0, 0), header, font=header_font)
    draw.text(((target_w - (hb[2] - hb[0])) // 2, y), header, font=header_font, fill=(255, 255, 255, 245))
    y += 52

    for ln in credit_lines:
        cb = draw.textbbox((0, 0), ln, font=body_font)
        draw.text(((target_w - (cb[2] - cb[0])) // 2, y), ln, font=body_font, fill=(210, 220, 235, 240))
        y += 42

    if music_lines:
        y += 14
        for ln in music_lines:
            mb = draw.textbbox((0, 0), ln, font=music_font)
            draw.text(((target_w - (mb[2] - mb[0])) // 2, y), ln, font=music_font, fill=(180, 195, 215, 225))
            y += 34

    return (
        ImageClip(np.asarray(img, dtype=np.uint8))
        .with_start(start_time)
        .with_duration(duration)
        .with_effects([FadeIn(0.4), FadeOut(0.5)])
    )


def _prepare_bgm_audio(
    audio_plan: AudioPlan,
    total_duration: float,
    cleanup_clips: list,
) -> AudioFileClip:
    """Trim or loop the selected BGM track to total_duration with smooth fade-in/out."""
    raw_audio = AudioFileClip(str(audio_plan.music_path))
    cleanup_clips.append(raw_audio)
    if raw_audio.duration < total_duration:
        trimmed = raw_audio.with_effects([AudioLoop(duration=total_duration)]).subclipped(0, total_duration)
    else:
        start_pt = max(0.0, min(audio_plan.bgm_start_sec, raw_audio.duration - total_duration))
        trimmed = raw_audio.subclipped(start_pt, start_pt + total_duration)
    audio_clip = trimmed.with_effects(
        [AudioFadeIn(min(0.6, total_duration * 0.1)), AudioFadeOut(min(3.0, total_duration * 0.35))]
    )
    cleanup_clips.append(audio_clip)
    return audio_clip


def _apply_bgm_ducking(bgm_clip, duck_intervals: list[tuple[float, float]], duck_level: float = 0.28, ramp_sec: float = 0.2):
    """Smoothly duck BGM volume during video segments that carry original ambient audio."""
    if not duck_intervals:
        return bgm_clip

    def _duck_transform(get_frame, t):
        frame = get_frame(t)
        if np.ndim(t) == 0:
            ts = np.array([float(t)], dtype=np.float64)
            scalar = True
        else:
            ts = np.asarray(t, dtype=np.float64)
            scalar = False
        gain = np.ones_like(ts, dtype=np.float64)
        for start_t, end_t in duck_intervals:
            in_core = (ts >= start_t) & (ts <= end_t)
            gain = np.where(in_core, np.minimum(gain, duck_level), gain)
            if ramp_sec > 0:
                fade_in_mask = (ts >= start_t - ramp_sec) & (ts < start_t)
                if np.any(fade_in_mask):
                    alpha = (ts - (start_t - ramp_sec)) / ramp_sec
                    ramp_g = 1.0 - (1.0 - duck_level) * np.clip(alpha, 0.0, 1.0)
                    gain = np.where(fade_in_mask, np.minimum(gain, ramp_g), gain)
                fade_out_mask = (ts > end_t) & (ts <= end_t + ramp_sec)
                if np.any(fade_out_mask):
                    alpha = (ts - end_t) / ramp_sec
                    ramp_g = duck_level + (1.0 - duck_level) * np.clip(alpha, 0.0, 1.0)
                    gain = np.where(fade_out_mask, np.minimum(gain, ramp_g), gain)
        if scalar:
            return frame * float(gain[0])
        if frame.ndim == 2:
            return frame * gain[:, None]
        return frame * gain

    return bgm_clip.transform(_duck_transform)


def _ease_in_out_cubic(p: float) -> float:
    p = max(0.0, min(1.0, float(p)))
    if p < 0.5:
        return 4.0 * p * p * p
    return 1.0 - ((-2.0 * p + 2.0) ** 3) / 2.0


def _build_photo_wall_canvas(
    center_image: Image.Image,
    wall_image_paths: list[Path],
    *,
    tile_w: int = 360,
    tile_h: int = 640,
    cols: int = 5,
    rows: int = 5,
    gap_px: int = 8,
    bg_color: tuple[int, int, int] = (14, 16, 22),
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """
    Assemble a cols x rows photo-wall mosaic placing center_image at the exact center
    and filling concentric outer rings with all inspected (including unselected) photos.
    Returns (canvas_rgb_image, center_box).
    """
    cols = max(3, int(cols) | 1)  # odd count so center tile is exact
    rows = max(3, int(rows) | 1)
    canvas_w = cols * tile_w + (cols - 1) * gap_px
    canvas_h = rows * tile_h + (rows - 1) * gap_px
    canvas = Image.new("RGB", (canvas_w, canvas_h), bg_color)

    center_c = cols // 2
    center_r = rows // 2
    cx0 = center_c * (tile_w + gap_px)
    cy0 = center_r * (tile_h + gap_px)
    center_box = (cx0, cy0, cx0 + tile_w, cy0 + tile_h)

    center_fitted = ImageOps.fit(
        center_image.convert("RGB"),
        (tile_w, tile_h),
        method=Image.Resampling.LANCZOS,
    )
    canvas.paste(center_fitted, (cx0, cy0))

    loaded_tiles: list[Image.Image] = []
    for p in wall_image_paths:
        try:
            with Image.open(p) as raw:
                im = ImageOps.exif_transpose(raw).convert("RGB")
                loaded_tiles.append(ImageOps.fit(im, (tile_w, tile_h), method=Image.Resampling.LANCZOS))
        except Exception:
            continue
        if len(loaded_tiles) >= cols * rows - 1:
            break

    if not loaded_tiles:
        loaded_tiles = [center_fitted]

    # Order outer cells in concentric rings radiating outward from center
    outer_cells: list[tuple[int, int]] = [
        (r, c)
        for r in range(rows)
        for c in range(cols)
        if not (r == center_r and c == center_c)
    ]
    outer_cells.sort(
        key=lambda rc: (
            max(abs(rc[0] - center_r), abs(rc[1] - center_c)),
            abs(rc[0] - center_r) + abs(rc[1] - center_c),
            rc[0],
            rc[1],
        )
    )

    placed_idx: dict[tuple[int, int], int] = {}
    cursor = 0
    n_tiles = len(loaded_tiles)
    for r, c in outer_cells:
        pick = cursor % n_tiles
        if n_tiles >= 3:
            neighbor_picks = {
                placed_idx.get((r - 1, c)),
                placed_idx.get((r + 1, c)),
                placed_idx.get((r, c - 1)),
                placed_idx.get((r, c + 1)),
            }
            for _ in range(n_tiles):
                if pick not in neighbor_picks:
                    break
                pick = (pick + 1) % n_tiles
        placed_idx[(r, c)] = pick
        cursor += 1
        x0 = c * (tile_w + gap_px)
        y0 = r * (tile_h + gap_px)
        canvas.paste(loaded_tiles[pick], (x0, y0))

    return canvas, center_box


def _compute_photo_wall_state(
    t: float,
    duration: float,
    canvas_w: int,
    canvas_h: int,
    center_box: tuple[int, int, int, int],
    *,
    zoom_start: float = 0.2,
    zoom_duration: float = 2.2,
    dim_tail_sec: float = 1.8,
) -> dict:
    """Compute viewport crop box, dim factor, and centered BGM credit alpha at time t."""
    dur = max(0.5, float(duration))
    t_clamped = max(0.0, min(dur, float(t)))
    cx0, cy0, cx1, cy1 = [float(v) for v in center_box]

    if t_clamped <= zoom_start:
        frac = 0.0
    elif t_clamped < zoom_start + zoom_duration:
        p_zoom = _ease_in_out_cubic((t_clamped - zoom_start) / max(0.1, zoom_duration))
        frac = 0.94 * p_zoom
    else:
        hold_len = max(0.1, dur - (zoom_start + zoom_duration))
        p_drift = max(0.0, min(1.0, (t_clamped - (zoom_start + zoom_duration)) / hold_len))
        frac = 0.94 + 0.06 * p_drift

    x0 = cx0 * (1.0 - frac)
    y0 = cy0 * (1.0 - frac)
    x1 = cx1 + (float(canvas_w) - cx1) * frac
    y1 = cy1 + (float(canvas_h) - cy1) * frac

    dim_start = max(0.0, dur - dim_tail_sec)
    if t_clamped <= dim_start:
        darken = 1.0
        bgm_alpha = 0.0
    else:
        p_dim = _ease_in_out_cubic((t_clamped - dim_start) / max(0.2, min(0.9, dim_tail_sec * 0.6)))
        darken = 1.0 - 0.40 * p_dim  # smoothly dim down to 0.60
        bgm_alpha = _ease_in_out_cubic((t_clamped - dim_start) / max(0.2, min(0.65, dim_tail_sec * 0.45)))

    return {
        "box": (x0, y0, x1, y1),
        "frac": frac,
        "darken": darken,
        "bgm_alpha": bgm_alpha,
    }


def _shorten_music_credit(music_credit: str) -> str:
    """Strip verbose license parentheticals so the outro BGM credit stays crisp on one line."""
    text = str(music_credit or "").strip()
    if not text:
        return ""
    cleaned = re.sub(r"\s*\(.*$", "", text).strip()
    cleaned = cleaned.replace("—", "·").replace("–", "-")
    return cleaned or text


def _make_centered_bgm_badge_rgba(
    music_credit: str,
    target_w: int,
    target_h: int,
    font_path: Optional[Path],
    *,
    position: str = "center",
) -> Optional[np.ndarray]:
    """Render subtle small BGM credit text layer (center or bottom safe area)."""
    text = _shorten_music_credit(music_credit)
    if not text:
        return None
    img = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    font_scale = 0.021 if position == "bottom" else 0.025
    font = _load_font(font_path, max(18, int(round(target_w * font_scale))))
    max_w = target_w - 120
    lines = _wrap_text_lines(draw, text, font, max_w, max_lines=1 if position == "bottom" else 2)
    if not lines:
        return None

    line_h = int(round(font.size * 1.4)) if hasattr(font, "size") else 32
    total_h = len(lines) * line_h
    pad_x, pad_y = (26, 12) if position == "bottom" else (32, 16)
    widths = [draw.textbbox((0, 0), ln, font=font)[2] - draw.textbbox((0, 0), ln, font=font)[0] for ln in lines]
    box_w = min(target_w - 96, max(widths) + pad_x * 2)
    box_h = total_h + pad_y * 2
    bx0 = (target_w - box_w) // 2
    by0 = (target_h - box_h - max(96, int(round(target_h * 0.06)))) if position == "bottom" else (target_h - box_h) // 2

    draw.rounded_rectangle(
        [(bx0, by0), (bx0 + box_w, by0 + box_h)],
        radius=18,
        fill=(14, 18, 26, 165),
        outline=(255, 255, 255, 60),
        width=1,
    )
    y = by0 + pad_y
    for ln, lw in zip(lines, widths):
        draw.text(((target_w - lw) // 2, y), ln, font=font, fill=(244, 246, 250, 238))
        y += line_h
    return np.asarray(img, dtype=np.uint8)


def _make_photo_wall_outro_clip(
    center_frame_rgb: np.ndarray,
    wall_image_paths: list[Path],
    *,
    music_credit: str = "",
    target_w: int = 1080,
    target_h: int = 1920,
    font_path: Optional[Path] = None,
    duration: float = 4.0,
    palette: Optional[dict] = None,
) -> VideoClip:
    """Render a 4.0s cinematic zoom-out outro revealing all checked photos in a unified wall."""
    pal = palette or _resolve_theme_palette()
    tile_w = max(240, int(round(target_w * 0.45)))
    tile_h = max(420, int(round(target_h * 0.45)))
    gap_px = max(4, int(round(target_w * 0.008)))

    center_pil = Image.fromarray(center_frame_rgb.astype(np.uint8)).convert("RGB")
    if center_pil.size != (target_w, target_h):
        center_pil = ImageOps.fit(center_pil, (target_w, target_h), method=Image.Resampling.LANCZOS)
    crisp_center_arr = np.asarray(center_pil, dtype=np.uint8)

    canvas, center_box = _build_photo_wall_canvas(
        center_image=center_pil,
        wall_image_paths=wall_image_paths,
        tile_w=tile_w,
        tile_h=tile_h,
        cols=5,
        rows=5,
        gap_px=gap_px,
        bg_color=pal["deep_bg"],
    )
    bgm_rgba = _make_centered_bgm_badge_rgba(music_credit, target_w, target_h, font_path)
    bgm_rgb = bgm_rgba[:, :, :3].astype(np.float32) if bgm_rgba is not None else None
    bgm_a_base = (bgm_rgba[:, :, 3:4].astype(np.float32) / 255.0) if bgm_rgba is not None else None

    def make_frame(t: float) -> np.ndarray:
        st = _compute_photo_wall_state(
            t,
            duration,
            canvas.width,
            canvas.height,
            center_box,
            zoom_start=0.2,
            zoom_duration=2.2,
            dim_tail_sec=1.8,
        )
        if st["frac"] <= 0.0005:
            frame = crisp_center_arr.astype(np.float32)
        else:
            x0, y0, x1, y1 = st["box"]
            crop = canvas.crop((x0, y0, x1, y1))
            resized = crop.resize((target_w, target_h), Image.Resampling.BILINEAR)
            frame = np.asarray(resized, dtype=np.float32)

        if st["darken"] < 0.999:
            frame = frame * float(st["darken"])

        if bgm_rgb is not None and bgm_a_base is not None and st["bgm_alpha"] > 0.001:
            alpha = bgm_a_base * float(st["bgm_alpha"])
            frame = frame * (1.0 - alpha) + bgm_rgb * alpha

        return np.clip(frame, 0, 255).astype(np.uint8)

    return VideoClip(make_frame, duration=duration)


OUTRO_STYLES: tuple[str, ...] = (
    "photo_wall_zoom_out",
    "filmstrip_roll",
    "journey_map_recap",
    "memory_rewind_flash",
)


def select_outro_style(
    *,
    requested_style: str = "",
    used_styles: Optional[list[str]] = None,
    has_map_route: bool = False,
    allow_journey_map: bool = True,
) -> str:
    """
    Pick one of the 4 outro styles:
    - Respects explicit requested_style (falling back to photo_wall_zoom_out if journey_map_recap is disallowed or lacks route points).
    - Otherwise rotates through eligible styles without repeating within each cycle or back-to-back.
    """
    map_allowed = bool(has_map_route and allow_journey_map)
    eligible = [s for s in OUTRO_STYLES if s != "journey_map_recap" or map_allowed]
    req = str(requested_style or "").strip().lower()
    if req in OUTRO_STYLES:
        if req == "journey_map_recap" and not map_allowed:
            return "photo_wall_zoom_out"
        return req

    history = [str(s).strip().lower() for s in (used_styles or []) if str(s).strip().lower() in eligible]
    n = len(eligible)
    if not history:
        return eligible[0]

    rem = len(history) % n
    current_cycle_used = set(history[-rem:]) if rem > 0 else set()
    candidates = [s for s in eligible if s not in current_cycle_used]
    if not candidates:
        candidates = list(eligible)
    last_used = history[-1]
    if len(candidates) > 1 and candidates[0] == last_used:
        candidates = [s for s in candidates if s != last_used]
    return candidates[0]


def _apply_tail_dim_and_bgm(
    frame: np.ndarray,
    t: float,
    duration: float,
    bgm_rgb: Optional[np.ndarray],
    bgm_a_base: Optional[np.ndarray],
    *,
    dim_tail_sec: float = 1.8,
) -> np.ndarray:
    """Apply uniform final 1.8s gentle dimming and small centered BGM credit fade-in."""
    dim_start = max(0.0, float(duration) - float(dim_tail_sec))
    if t > dim_start:
        p_dim = _ease_in_out_cubic((t - dim_start) / max(0.2, min(0.9, dim_tail_sec * 0.6)))
        darken = 1.0 - 0.40 * p_dim
        frame = frame * darken
        if bgm_rgb is not None and bgm_a_base is not None:
            bgm_alpha = _ease_in_out_cubic((t - dim_start) / max(0.2, min(0.65, dim_tail_sec * 0.45)))
            if bgm_alpha > 0.001:
                alpha = bgm_a_base * float(bgm_alpha)
                frame = frame * (1.0 - alpha) + bgm_rgb * alpha
    return np.clip(frame, 0, 255).astype(np.uint8)


def _build_filmstrip_canvas(
    center_image: Image.Image,
    wall_image_paths: list[Path],
    *,
    frame_w: int = 540,
    frame_h: int = 960,
    max_frames: int = 6,
    font_path: Optional[Path] = None,
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Build a horizontal 35mm filmstrip canvas with top/bottom sprocket holes; frame 0 is center_image."""
    max_frames = max(3, int(max_frames))
    frame0 = ImageOps.fit(center_image.convert("RGB"), (frame_w, frame_h), method=Image.Resampling.LANCZOS)
    frames: list[Image.Image] = [frame0]
    for p in wall_image_paths:
        if len(frames) >= max_frames:
            break
        try:
            with Image.open(p) as raw:
                im = ImageOps.exif_transpose(raw).convert("RGB")
                frames.append(ImageOps.fit(im, (frame_w, frame_h), method=Image.Resampling.LANCZOS))
        except Exception:
            continue
    while len(frames) < max_frames:
        frames.append(frames[len(frames) % max(1, len(frames))])

    border_h = max(48, int(round(frame_h * 0.11)))
    gap_x = max(14, int(round(frame_w * 0.045)))
    pad_x = max(20, int(round(frame_w * 0.06)))
    canvas_w = pad_x * 2 + len(frames) * frame_w + (len(frames) - 1) * gap_x
    canvas_h = frame_h + border_h * 2

    canvas = Image.new("RGB", (canvas_w, canvas_h), (14, 14, 16))
    draw = ImageDraw.Draw(canvas)

    # Top and bottom 35mm sprocket holes
    hole_w = max(14, int(round(frame_w * 0.055)))
    hole_h = max(18, int(round(border_h * 0.42)))
    hole_step = max(hole_w * 2, int(round(frame_w * 0.14)))
    top_y = (border_h - hole_h) // 2
    bot_y = canvas_h - border_h + (border_h - hole_h) // 2
    for hx in range(pad_x // 2, canvas_w - hole_w, hole_step):
        draw.rounded_rectangle([(hx, top_y), (hx + hole_w, top_y + hole_h)], radius=4, fill=(235, 232, 224))
        draw.rounded_rectangle([(hx, bot_y), (hx + hole_w, bot_y + hole_h)], radius=4, fill=(235, 232, 224))

    label_font = _load_font(font_path, max(14, int(round(border_h * 0.24))))
    frame0_box = (pad_x, border_h, pad_x + frame_w, border_h + frame_h)
    for idx, fim in enumerate(frames):
        fx = pad_x + idx * (frame_w + gap_x)
        canvas.paste(fim, (fx, border_h))
        code = f"{idx + 1:02d}A"
        draw.text((fx + 6, border_h + frame_h + 4), code, font=label_font, fill=(212, 168, 92))

    return canvas, frame0_box


def _make_filmstrip_roll_outro_clip(
    center_frame_rgb: np.ndarray,
    wall_image_paths: list[Path],
    *,
    music_credit: str = "",
    target_w: int = 1080,
    target_h: int = 1920,
    font_path: Optional[Path] = None,
    duration: float = 4.0,
) -> VideoClip:
    """Render a 4.0s 35mm filmstrip outro: zoom out from frame 0, roll horizontally across frames, dim + BGM."""
    center_pil = Image.fromarray(center_frame_rgb.astype(np.uint8)).convert("RGB")
    if center_pil.size != (target_w, target_h):
        center_pil = ImageOps.fit(center_pil, (target_w, target_h), method=Image.Resampling.LANCZOS)
    crisp_center_arr = np.asarray(center_pil, dtype=np.uint8)

    frame_w = max(270, int(round(target_w * 0.52)))
    frame_h = max(480, int(round(target_h * 0.52)))
    strip, f0_box = _build_filmstrip_canvas(
        center_pil,
        wall_image_paths,
        frame_w=frame_w,
        frame_h=frame_h,
        max_frames=6,
        font_path=font_path,
    )
    bgm_rgba = _make_centered_bgm_badge_rgba(music_credit, target_w, target_h, font_path)
    bgm_rgb = bgm_rgba[:, :, :3].astype(np.float32) if bgm_rgba is not None else None
    bgm_a_base = (bgm_rgba[:, :, 3:4].astype(np.float32) / 255.0) if bgm_rgba is not None else None

    aspect = target_w / max(target_h, 1)
    # Full filmstrip height view width matching 9:16 aspect
    view_h_full = float(strip.height)
    view_w_full = view_h_full * aspect
    f0_x0, f0_y0, f0_x1, f0_y1 = [float(v) for v in f0_box]
    f0_cx = (f0_x0 + f0_x1) / 2.0
    max_cx = max(f0_cx, float(strip.width) - view_w_full / 2.0)

    def make_frame(t: float) -> np.ndarray:
        t_c = max(0.0, min(duration, float(t)))
        if t_c <= 0.15:
            frame = crisp_center_arr.astype(np.float32)
        else:
            p_zoom = _ease_in_out_cubic((t_c - 0.15) / 0.65)
            cur_h = (f0_y1 - f0_y0) + (view_h_full - (f0_y1 - f0_y0)) * p_zoom
            cur_w = cur_h * aspect
            p_roll = _ease_in_out_cubic((t_c - 0.65) / max(0.5, duration - 1.25))
            start_cx = max(cur_w / 2.0, f0_cx)
            end_cx = max(start_cx, min(max_cx, float(strip.width) - cur_w / 2.0))
            cx = start_cx + (end_cx - start_cx) * p_roll
            cy = float(strip.height) / 2.0

            x0 = max(0.0, min(float(strip.width) - cur_w, cx - cur_w / 2.0))
            y0 = max(0.0, min(float(strip.height) - cur_h, cy - cur_h / 2.0))
            crop = strip.crop((x0, y0, x0 + cur_w, y0 + cur_h))
            frame = np.asarray(crop.resize((target_w, target_h), Image.Resampling.BILINEAR), dtype=np.float32)

        return _apply_tail_dim_and_bgm(frame, t_c, duration, bgm_rgb, bgm_a_base)

    return VideoClip(make_frame, duration=duration)


def _make_map_photo_pin_rgba(
    photo_path: Path,
    size: int = 124,
    angle_deg: float = 0.0,
) -> Optional[Image.Image]:
    """Pre-render a polaroid-style photo card with white border, wider chin, drop shadow, and gentle tilt."""
    try:
        with Image.open(photo_path) as raw:
            im = ImageOps.exif_transpose(raw).convert("RGB")
            sq = ImageOps.fit(im, (size, size), method=Image.Resampling.LANCZOS)
    except Exception:
        return None
    border = max(5, int(round(size * 0.05)))
    chin = max(12, int(round(size * 0.14)))
    shadow_pad = 10
    card_w = size + border * 2
    card_h = size + border + chin
    base = Image.new("RGBA", (card_w + shadow_pad * 2, card_h + shadow_pad * 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(base)
    # Soft drop shadow + warm white polaroid body
    d.rounded_rectangle(
        [(shadow_pad + 3, shadow_pad + 5), (shadow_pad + card_w + 3, shadow_pad + card_h + 5)],
        radius=10,
        fill=(18, 22, 30, 95),
    )
    d.rounded_rectangle(
        [(shadow_pad, shadow_pad), (shadow_pad + card_w, shadow_pad + card_h)],
        radius=8,
        fill=(252, 250, 245, 252),
        outline=(228, 222, 210, 230),
        width=1,
    )
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle([(0, 0), (size - 1, size - 1)], radius=4, fill=255)
    base.paste(sq, (shadow_pad + border, shadow_pad + border), mask)
    if abs(angle_deg) > 0.1:
        base = base.rotate(angle_deg, resample=Image.Resampling.BICUBIC, expand=True)
    return base


def _make_journey_map_recap_outro_clip(
    center_frame_rgb: np.ndarray,
    route_points: list[dict],
    *,
    music_credit: str = "",
    target_w: int = 1080,
    target_h: int = 1920,
    font_path: Optional[Path] = None,
    duration: float = 6.5,
    palette: Optional[dict] = None,
    map_tile_cache_dir: Optional[Path] = None,
) -> VideoClip:
    """Render a soft Japanese-magazine map recap with chronological glowing dots, ripples, tilted polaroid cards (no route lines or text labels), and bottom BGM credit."""
    pal = palette or _resolve_theme_palette()
    center_pil = Image.fromarray(center_frame_rgb.astype(np.uint8)).convert("RGB")
    if center_pil.size != (target_w, target_h):
        center_pil = ImageOps.fit(center_pil, (target_w, target_h), method=Image.Resampling.LANCZOS)
    crisp_center_arr = np.asarray(center_pil, dtype=np.float32)

    pts_latlng = [(float(p["lat"]), float(p["lng"])) for p in route_points]
    base_w = int(round(target_w * 1.24))
    base_h = int(round(target_h * 1.24))
    map_base, project = _render_map_canvas(
        pts_latlng,
        base_w,
        base_h,
        pal,
        tile_source="osm",
        cache_dir=map_tile_cache_dir,
    )
    map_base = _apply_japanese_map_grade(map_base)
    proj_pts = [project(lat, lng) for lat, lng in pts_latlng]
    bgm_rgba = _make_centered_bgm_badge_rgba(music_credit, target_w, target_h, font_path, position="bottom")
    bgm_rgb = bgm_rgba[:, :, :3].astype(np.float32) if bgm_rgba is not None else None
    bgm_a_base = (bgm_rgba[:, :, 3:4].astype(np.float32) / 255.0) if bgm_rgba is not None else None

    def _overlap_metrics(
        box: tuple[int, int, int, int],
        existing_boxes: list[tuple[int, int, int, int]],
    ) -> tuple[float, float]:
        x0, y0, x1, y1 = box
        box_area = max(1, (x1 - x0) * (y1 - y0))
        max_ratio = 0.0
        total_inter = 0
        for ox0, oy0, ox1, oy1 in existing_boxes:
            ix = max(0, min(x1, ox1) - max(x0, ox0))
            iy = max(0, min(y1, oy1) - max(y0, oy0))
            inter = ix * iy
            if inter > 0:
                ob_area = max(1, (ox1 - ox0) * (oy1 - oy0))
                ratio = inter / max(1, min(box_area, ob_area))
                if ratio > max_ratio:
                    max_ratio = ratio
                total_inter += inter
        return max_ratio, total_inter / box_area

    # Pre-render tilted polaroid photo cards and compute overlapping scrapbook layout (fitting 25-30 cards near real pins)
    photo_thumb_size = max(90, int(round(base_w * 0.082)))
    tilt_cycle = (-6.0, 4.8, -3.2, 5.5, -4.5, 3.0, 6.2, -5.0, 2.4, -3.8)
    placed_photos: list[tuple[int, int, int, Image.Image]] = []  # (stop_idx, cx, cy, rgba_card)
    placed_boxes: list[tuple[int, int, int, int]] = []
    safe_margin_x = 24
    safe_margin_top = 48
    safe_margin_bottom = int(round(base_h * 0.13))  # reserve bottom safe zone for BGM pill

    def _compass_offsets(radius: int) -> list[tuple[int, int]]:
        diag = int(round(radius * 0.72))
        return [
            (0, -radius),        # above
            (diag, -diag),       # top-right
            (-diag, -diag),      # top-left
            (diag, diag),        # bottom-right
            (-diag, diag),       # bottom-left
            (0, radius),         # below
            (radius, 0),         # right
            (-radius, 0),        # left
        ]

    d_core = int(round(photo_thumb_size * 0.42))
    d_in = int(round(photo_thumb_size * 0.78))
    d_mid = int(round(photo_thumb_size * 1.18))
    d_out = int(round(photo_thumb_size * 1.60))
    d_far = int(round(photo_thumb_size * 2.05))
    close_offsets = _compass_offsets(d_core) + _compass_offsets(d_in)
    all_offsets = close_offsets + _compass_offsets(d_mid) + _compass_offsets(d_out) + _compass_offsets(d_far)

    for idx, pt in enumerate(route_points):
        p_raw = pt.get("photo_path")
        if not (p_raw and Path(str(p_raw)).is_file()):
            continue
        angle = tilt_cycle[len(placed_photos) % len(tilt_cycle)]
        pin_img = _make_map_photo_pin_rgba(Path(str(p_raw)), size=photo_thumb_size, angle_deg=angle)
        if pin_img is None:
            continue
        px, py = proj_pts[idx]
        pw, ph = pin_img.size

        in_bounds_candidates: list[tuple[bool, int, int, int, int, tuple[int, int, int, int]]] = []
        for off_idx, (ox, oy) in enumerate(all_offsets):
            cx, cy = int(round(px + ox)), int(round(py + oy))
            x0, y0 = cx - pw // 2, cy - ph // 2
            x1, y1 = x0 + pw, y0 + ph
            if x0 < safe_margin_x or y0 < safe_margin_top or x1 > base_w - safe_margin_x or y1 > base_h - safe_margin_bottom:
                continue
            in_bounds_candidates.append((off_idx < len(close_offsets), cx, cy, ox, oy, (x0, y0, x1, y1)))

        chosen: Optional[tuple[int, int, tuple[int, int, int, int]]] = None
        # Pass 1: tight same-spot clustering (d_core + d_in, first 16 offsets)
        for is_close, cx, cy, _ox, _oy, box in in_bounds_candidates:
            if not is_close:
                continue
            max_r, tot_r = _overlap_metrics(box, placed_boxes)
            if max_r <= 0.24 and tot_r <= 0.42:
                chosen = (cx, cy, box)
                break

        # Pass 2: natural scrapbook overlap up to 36% (68% cumulative)
        if chosen is None:
            best_score_f: Optional[float] = None
            far_denom = max(1.0, float(d_far))
            for _is_close, cx, cy, ox, oy, box in in_bounds_candidates:
                max_r, tot_r = _overlap_metrics(box, placed_boxes)
                if max_r <= 0.36 and tot_r <= 0.68:
                    score_f = max_r * 0.55 + (math.hypot(ox, oy) / far_denom) * 0.45
                    if best_score_f is None or score_f < best_score_f:
                        best_score_f = score_f
                        chosen = (cx, cy, box)

        # Pass 3: dense-cluster fallback up to 46% (92% cumulative)
        if chosen is None:
            best_score_f3: Optional[float] = None
            far_denom = max(1.0, float(d_far))
            for _is_close, cx, cy, ox, oy, box in in_bounds_candidates:
                max_r, tot_r = _overlap_metrics(box, placed_boxes)
                if max_r <= 0.46 and tot_r <= 0.92:
                    score_f3 = (math.hypot(ox, oy) / far_denom) * 0.50 + max_r * 0.50
                    if best_score_f3 is None or score_f3 < best_score_f3:
                        best_score_f3 = score_f3
                        chosen = (cx, cy, box)

        if chosen is not None:
            placed_boxes.append(chosen[2])
            placed_photos.append((idx, chosen[0], chosen[1], pin_img))

    # Compute overall bounding center for smooth zoom-out overview
    xs = [p[0] for p in proj_pts]
    ys = [p[1] for p in proj_pts]
    all_cx = (min(xs) + max(xs)) / 2.0
    all_cy = (min(ys) + max(ys)) / 2.0
    start_cx, start_cy = proj_pts[0]

    draw_start = 0.30
    draw_span = max(2.2, float(duration) - 2.0)
    zoom_span = max(1.6, float(duration) - 2.0)
    active_rgb = _blend_rgb(pal["accent_rgb"], (198, 86, 68), 0.72)
    n_pins = len(placed_photos)
    n_pts = len(proj_pts)

    def make_frame(t: float) -> np.ndarray:
        t_c = max(0.0, min(duration, float(t)))
        canvas = map_base.copy().convert("RGBA")
        draw = ImageDraw.Draw(canvas, "RGBA")

        # Layer 1: Chronological glowing dots + soft expanding ripples (no route or leader lines)
        if n_pins > 0:
            for order_idx, (stop_idx, _cx, _cy, _card_rgba) in enumerate(placed_photos):
                trigger_t = draw_start + (order_idx / max(1, n_pins - 1)) * draw_span if n_pins > 1 else draw_start
                if t_c < trigger_t:
                    continue
                dt = t_c - trigger_t
                dot_a = min(1.0, dt / 0.14)
                px, py = proj_pts[stop_idx]
                draw.ellipse([(px - 16, py - 16), (px + 16, py + 16)], fill=(*active_rgb, int(72 * dot_a)))
                draw.ellipse([(px - 10, py - 10), (px + 10, py + 10)], fill=(255, 252, 246, int(235 * dot_a)))
                draw.ellipse([(px - 6, py - 6), (px + 6, py + 6)], fill=(*active_rgb, int(255 * dot_a)))
                if dt <= 0.48:
                    rip_p = dt / 0.48
                    rip_r = 10 + 28 * rip_p
                    rip_a = int(round(195 * (1.0 - rip_p)))
                    draw.ellipse(
                        [(px - rip_r, py - rip_r), (px + rip_r, py + rip_r)],
                        outline=(*active_rgb, rip_a),
                        width=3,
                    )
        else:
            for order_idx, (px, py) in enumerate(proj_pts):
                trigger_t = draw_start + (order_idx / max(1, n_pts - 1)) * draw_span if n_pts > 1 else draw_start
                if t_c < trigger_t:
                    continue
                dt = t_c - trigger_t
                dot_a = min(1.0, dt / 0.14)
                draw.ellipse([(px - 16, py - 16), (px + 16, py + 16)], fill=(*active_rgb, int(72 * dot_a)))
                draw.ellipse([(px - 10, py - 10), (px + 10, py + 10)], fill=(255, 252, 246, int(235 * dot_a)))
                draw.ellipse([(px - 6, py - 6), (px + 6, py + 6)], fill=(*active_rgb, int(255 * dot_a)))
                if dt <= 0.48:
                    rip_p = dt / 0.48
                    rip_r = 10 + 28 * rip_p
                    rip_a = int(round(195 * (1.0 - rip_p)))
                    draw.ellipse(
                        [(px - rip_r, py - rip_r), (px + rip_r, py + rip_r)],
                        outline=(*active_rgb, rip_a),
                        width=3,
                    )

        # Layer 2: Polaroid cards pop in 0.06s after each dot in chronological order
        for order_idx, (_stop_idx, cx, cy, card_rgba) in enumerate(placed_photos):
            trigger_t = draw_start + (order_idx / max(1, n_pins - 1)) * draw_span if n_pins > 1 else draw_start
            card_t = t_c - (trigger_t + 0.06)
            if card_t <= 0.0:
                continue
            pop_p = min(1.0, card_t / 0.22)
            eased = _ease_in_out_cubic(pop_p)
            if pop_p < 0.999:
                scale = 0.72 + 0.28 * eased
                cw = max(16, int(round(card_rgba.width * scale)))
                ch = max(16, int(round(card_rgba.height * scale)))
                scaled = card_rgba.resize((cw, ch), Image.Resampling.BILINEAR)
                if eased < 0.999:
                    alpha_ch = scaled.getchannel("A").point(lambda a: int(a * eased))
                    scaled.putalpha(alpha_ch)
                canvas.paste(scaled, (cx - cw // 2, cy - ch // 2), scaled)
            else:
                canvas.paste(card_rgba, (cx - card_rgba.width // 2, cy - card_rgba.height // 2), card_rgba)

        # Smooth zoom-in (1.16x near first point) -> zoom-out (1.0x full overview)
        z_p = _ease_in_out_cubic((t_c - 0.30) / zoom_span)
        zoom = 1.16 - 0.16 * z_p
        cur_cx = start_cx + (all_cx - start_cx) * z_p
        cur_cy = start_cy + (all_cy - start_cy) * z_p
        win_w = min(float(base_w), max(float(target_w), float(base_w) / zoom))
        win_h = min(float(base_h), max(float(target_h), float(base_h) / zoom))
        x0 = max(0.0, min(float(base_w) - win_w, cur_cx - win_w / 2.0))
        y0 = max(0.0, min(float(base_h) - win_h, cur_cy - win_h / 2.0))
        crop = canvas.convert("RGB").crop((x0, y0, x0 + win_w, y0 + win_h))
        map_arr = np.asarray(crop.resize((target_w, target_h), Image.Resampling.BILINEAR), dtype=np.float32)

        # Soft cross-dissolve from last frame into map over first 0.5s
        if t_c < 0.5:
            dissolve = _ease_in_out_cubic(t_c / 0.5)
            frame = crisp_center_arr * (1.0 - dissolve) + map_arr * dissolve
        else:
            frame = map_arr

        return _apply_tail_dim_and_bgm(frame, t_c, duration, bgm_rgb, bgm_a_base, dim_tail_sec=1.4)

    return VideoClip(make_frame, duration=duration)


def _make_memory_rewind_flash_outro_clip(
    center_frame_rgb: np.ndarray,
    flash_image_paths: list[Path],
    hero_image_path: Optional[Path],
    *,
    music_credit: str = "",
    target_w: int = 1080,
    target_h: int = 1920,
    font_path: Optional[Path] = None,
    duration: float = 4.0,
) -> VideoClip:
    """Render a 4.0s memory rewind flash outro: rapid montage of 6-8 moments landing on top-scored hero photo."""
    center_pil = Image.fromarray(center_frame_rgb.astype(np.uint8)).convert("RGB")
    if center_pil.size != (target_w, target_h):
        center_pil = ImageOps.fit(center_pil, (target_w, target_h), method=Image.Resampling.LANCZOS)
    crisp_center_arr = np.asarray(center_pil, dtype=np.float32)

    flash_arrays: list[np.ndarray] = []
    for p in flash_image_paths[:8]:
        try:
            with Image.open(p) as raw:
                im = ImageOps.exif_transpose(raw).convert("RGB")
                fitted = ImageOps.fit(im, (target_w, target_h), method=Image.Resampling.LANCZOS)
                flash_arrays.append(np.asarray(fitted, dtype=np.float32))
        except Exception:
            continue
    if not flash_arrays:
        flash_arrays = [crisp_center_arr]

    hero_pil = center_pil
    if hero_image_path and Path(hero_image_path).is_file():
        try:
            with Image.open(hero_image_path) as raw:
                im = ImageOps.exif_transpose(raw).convert("RGB")
                hero_w = int(round(target_w * 1.10))
                hero_h = int(round(target_h * 1.10))
                hero_pil = ImageOps.fit(im, (hero_w, hero_h), method=Image.Resampling.LANCZOS)
        except Exception:
            hero_pil = center_pil.resize((int(round(target_w * 1.10)), int(round(target_h * 1.10))), Image.Resampling.LANCZOS)
    else:
        hero_pil = center_pil.resize((int(round(target_w * 1.10)), int(round(target_h * 1.10))), Image.Resampling.LANCZOS)

    bgm_rgba = _make_centered_bgm_badge_rgba(music_credit, target_w, target_h, font_path)
    bgm_rgb = bgm_rgba[:, :, :3].astype(np.float32) if bgm_rgba is not None else None
    bgm_a_base = (bgm_rgba[:, :, 3:4].astype(np.float32) / 255.0) if bgm_rgba is not None else None

    flash_start = 0.35
    flash_end = 1.80
    flash_span = max(0.2, flash_end - flash_start)
    n_flash = len(flash_arrays)

    def make_frame(t: float) -> np.ndarray:
        t_c = max(0.0, min(duration, float(t)))
        if t_c < flash_start:
            frame = crisp_center_arr
        elif t_c < flash_end:
            pos = ((t_c - flash_start) / flash_span) * n_flash
            idx = min(n_flash - 1, int(math.floor(pos)))
            frac = pos - idx
            if frac > 0.75 and idx + 1 < n_flash:
                blend = (frac - 0.75) / 0.25
                frame = flash_arrays[idx] * (1.0 - blend) + flash_arrays[idx + 1] * blend
            else:
                frame = flash_arrays[idx]
        else:
            # Slow pull-back on highest-scored hero photo (1.08x -> 1.0x)
            p_hero = _ease_in_out_cubic((t_c - flash_end) / max(0.4, duration - flash_end))
            zoom = 1.08 - 0.08 * p_hero
            cw = hero_pil.width / zoom
            ch = hero_pil.height / zoom
            x0 = (hero_pil.width - cw) / 2.0
            y0 = (hero_pil.height - ch) / 2.0
            crop = hero_pil.crop((x0, y0, x0 + cw, y0 + ch))
            frame = np.asarray(crop.resize((target_w, target_h), Image.Resampling.BILINEAR), dtype=np.float32)

        return _apply_tail_dim_and_bgm(frame, t_c, duration, bgm_rgb, bgm_a_base)

    return VideoClip(make_frame, duration=duration)


def _resolve_encode_settings() -> dict:
    """Resolve fast, multi-core H.264 encode settings aligned with Cloud Run vCPU count."""
    preset = str(os.environ.get("VIDEO_ENCODE_PRESET", "veryfast") or "veryfast").strip()
    raw_threads = str(os.environ.get("VIDEO_ENCODE_THREADS", "") or "").strip()
    if raw_threads.isdigit() and int(raw_threads) > 0:
        threads = min(16, max(1, int(raw_threads)))
    else:
        cpu_n = os.cpu_count() or 4
        threads = min(16, max(2, cpu_n))
    return {
        "preset": preset,
        "threads": threads,
        "ffmpeg_params": ["-crf", "21", "-movflags", "+faststart"],
    }


def render_highlight_video(
    edl: EditDecisionList,
    media_map: dict[str, MediaItem],
    features_map: dict[str, VisionFeatures],
    audio_plan: Optional[AudioPlan],
    output_path: Path,
    target_w: int = 1080,
    target_h: int = 1920,
    fps: int = 30,
    font_path: Optional[Path] = None,
    theme_primary_color: str = "",
    theme_bg_color: str = "",
    handdrawn_map_path: Optional[Path] = None,
    handdrawn_map_bounds: Optional[dict[str, float]] = None,
    map_tile_source: str = "osm",
    map_tile_cache_dir: Optional[Path] = None,
    outro_wall_items: Optional[list[MediaItem]] = None,
    outro_wall_duration_sec: float = 4.0,
    outro_style: str = "photo_wall_zoom_out",
    outro_route_points: Optional[list[dict]] = None,
) -> float:
    """Stage 5: Render the final 1080x1920 highlight video with trip theme colors, story cards, map transitions, award badges, and ducked BGM."""
    palette = _resolve_theme_palette(theme_primary_color, theme_bg_color)
    cleanup_clips: list = []
    video_clips: list[VideoClip] = []
    landmark_overlays: list[ImageClip] = []
    caption_overlays: list[ImageClip] = []
    video_audio_tracks: list = []
    duck_intervals: list[tuple[float, float]] = []

    # Standalone story cards (quote wall and menu cards) are disabled.
    cards_by_index: dict[int, list[StoryCard]] = {}

    maps_by_index: dict[int, list[MapTransition]] = {}
    for mt in (edl.map_transitions or []):
        maps_by_index.setdefault(int(mt.after_clip_index), []).append(mt)

    try:
        current_time = 0.0
        landmark_spans: list[tuple[str, float, float]] = []

        def _append_interludes_at(idx_key: int) -> None:
            nonlocal current_time
            for mt in maps_by_index.get(idx_key, []):
                map_clip = _make_map_transition_clip(
                    mt,
                    handdrawn_map_path=Path(handdrawn_map_path) if handdrawn_map_path else None,
                    bounds=handdrawn_map_bounds,
                    target_w=target_w,
                    target_h=target_h,
                    font_path=font_path,
                    palette=palette,
                    map_tile_source=map_tile_source,
                    map_tile_cache_dir=map_tile_cache_dir,
                )
                video_clips.append(map_clip)
                cleanup_clips.append(map_clip)
                current_time += float(map_clip.duration)
            for card in cards_by_index.get(idx_key, []):
                card_clip = _make_story_card_clip(card, target_w, target_h, font_path, palette=palette)
                video_clips.append(card_clip)
                cleanup_clips.append(card_clip)
                current_time += float(card_clip.duration)

        _append_interludes_at(0)

        valid_clip_idx = 0
        for edl_clip in edl.clips:
            item = media_map.get(edl_clip.media_id)
            if item is None:
                continue
            valid_clip_idx += 1
            feat = features_map.get(item.media_id)
            if item.media_type == "video":
                clip, _ = _build_video_subclip(item, edl_clip, target_w, target_h, cleanup_clips)
            else:
                clip = _build_ken_burns_photo_clip(item, edl_clip, feat, target_w, target_h)
                cleanup_clips.append(clip)

            video_clips.append(clip)
            lbl_clean = str(edl_clip.landmark_label or "").strip()
            if lbl_clean:
                if (
                    landmark_spans
                    and landmark_spans[-1][0] == lbl_clean
                    and abs(landmark_spans[-1][2] - current_time) < 1e-4
                ):
                    prev_lbl, prev_start, _ = landmark_spans[-1]
                    landmark_spans[-1] = (prev_lbl, prev_start, current_time + edl_clip.duration_sec)
                else:
                    landmark_spans.append((lbl_clean, current_time, current_time + edl_clip.duration_sec))
            if edl_clip.caption_text:
                cap = _make_caption_overlay(
                    edl_clip.caption_text,
                    target_w=target_w,
                    target_h=target_h,
                    font_path=font_path,
                    duration=edl_clip.duration_sec,
                    start_time=current_time,
                    palette=palette,
                )
                caption_overlays.append(cap)
                cleanup_clips.append(cap)
            current_time += edl_clip.duration_sec
            _append_interludes_at(valid_clip_idx)

        for lbl_clean, span_start, span_end in landmark_spans:
            badge = _make_landmark_badge(
                lbl_clean,
                target_w=target_w,
                font_path=font_path,
                duration=span_end - span_start,
                start_time=span_start,
                palette=palette,
            )
            landmark_overlays.append(badge)
            cleanup_clips.append(badge)

        # Append any interludes whose after_clip_index exceeded valid_clip_idx
        extra_keys = sorted((set(cards_by_index.keys()) | set(maps_by_index.keys())) - set(range(0, valid_clip_idx + 1)))
        for idx_key in extra_keys:
            _append_interludes_at(idx_key)

        if not video_clips:
            raise ValueError("No valid clips available to render highlight video.")

        music_credit = audio_plan.music_credit if audio_plan else ""
        base_duration = sum(float(getattr(vc, "duration", 0.0) or 0.0) for vc in video_clips)
        used_photo_wall_outro = False
        if outro_wall_duration_sec > 0 and base_duration >= 10.0:
            candidate_wall = outro_wall_items if outro_wall_items is not None else list(media_map.values())
            wall_paths: list[Path] = []
            seen_wp: set[str] = set()
            for wm in candidate_wall:
                p = wm.thumbnail_path or wm.file_path
                if p and Path(p).is_file():
                    key = str(Path(p).resolve())
                    if key not in seen_wp:
                        seen_wp.add(key)
                        wall_paths.append(Path(p))
            try:
                last_clip = video_clips[-1]
                last_t = max(0.0, float(last_clip.duration or 0.1) - (1.0 / max(fps, 1)))
                last_frame_rgb = last_clip.get_frame(last_t)
                chosen_style = select_outro_style(
                    requested_style=outro_style,
                    has_map_route=bool(outro_route_points and len(outro_route_points) >= 2),
                )
                if chosen_style == "filmstrip_roll":
                    outro_wall_clip = _make_filmstrip_roll_outro_clip(
                        center_frame_rgb=last_frame_rgb,
                        wall_image_paths=wall_paths,
                        music_credit=music_credit,
                        target_w=target_w,
                        target_h=target_h,
                        font_path=font_path,
                        duration=float(outro_wall_duration_sec),
                    )
                elif chosen_style == "journey_map_recap" and outro_route_points and len(outro_route_points) >= 2:
                    outro_wall_clip = _make_journey_map_recap_outro_clip(
                        center_frame_rgb=last_frame_rgb,
                        route_points=outro_route_points,
                        music_credit=music_credit,
                        target_w=target_w,
                        target_h=target_h,
                        font_path=font_path,
                        duration=float(outro_wall_duration_sec),
                        palette=palette,
                        map_tile_cache_dir=map_tile_cache_dir,
                    )
                elif chosen_style == "memory_rewind_flash":
                    # Pick highest-scored photo in features_map as final hero frame
                    best_hero_path: Optional[Path] = None
                    best_hero_score = -1.0
                    for mid, m_obj in media_map.items():
                        if m_obj.media_type != "photo":
                            continue
                        p_cand = m_obj.file_path if m_obj.file_path and Path(m_obj.file_path).is_file() else m_obj.thumbnail_path
                        if not p_cand or not Path(p_cand).is_file():
                            continue
                        f_obj = features_map.get(mid)
                        sc = float(getattr(f_obj, "decision_score", None) or getattr(f_obj, "overall_score", 0.0) or 0.0)
                        if sc > best_hero_score:
                            best_hero_score = sc
                            best_hero_path = Path(p_cand)
                    outro_wall_clip = _make_memory_rewind_flash_outro_clip(
                        center_frame_rgb=last_frame_rgb,
                        flash_image_paths=wall_paths,
                        hero_image_path=best_hero_path,
                        music_credit=music_credit,
                        target_w=target_w,
                        target_h=target_h,
                        font_path=font_path,
                        duration=float(outro_wall_duration_sec),
                    )
                else:
                    outro_wall_clip = _make_photo_wall_outro_clip(
                        center_frame_rgb=last_frame_rgb,
                        wall_image_paths=wall_paths,
                        music_credit=music_credit,
                        target_w=target_w,
                        target_h=target_h,
                        font_path=font_path,
                        duration=float(outro_wall_duration_sec),
                        palette=palette,
                    )
                video_clips.append(outro_wall_clip)
                cleanup_clips.append(outro_wall_clip)
                used_photo_wall_outro = True
            except Exception as exc:
                print(f"[renderer] outro ({outro_style}) skipped: {exc}")

        base_video = concatenate_videoclips(video_clips, method="compose")
        cleanup_clips.append(base_video)
        total_duration = float(base_video.duration)

        layers: list[VideoClip] = [base_video]
        if edl.title:
            intro_dur = min(2.4, total_duration * 0.45)
            intro_sub = "" if (edl.subtitle and edl.title.startswith(edl.subtitle)) else edl.subtitle
            title_clip = _make_title_overlay(
                edl.title,
                intro_sub,
                target_w=target_w,
                target_h=target_h,
                font_path=font_path,
                duration=intro_dur,
                palette=palette,
            )
            layers.append(title_clip)
            cleanup_clips.append(title_clip)
        layers.extend(landmark_overlays)
        layers.extend(caption_overlays)

        if not used_photo_wall_outro and total_duration >= 2.0 and music_credit:
            outro_dur = min(2.4, total_duration * 0.3)
            outro_clip = _make_outro_overlay(
                [],
                music_credit=music_credit,
                target_w=target_w,
                target_h=target_h,
                font_path=font_path,
                start_time=max(0.0, total_duration - outro_dur),
                duration=outro_dur,
            )
            layers.append(outro_clip)
            cleanup_clips.append(outro_clip)

        final_video = CompositeVideoClip(layers, size=(target_w, target_h)).with_duration(total_duration)
        final_video = final_video.with_effects([FadeOut(min(1.0, total_duration * 0.2))])
        cleanup_clips.append(final_video)

        audio_clip = None
        if audio_plan and audio_plan.music_path.exists():
            # Always keep BGM at full volume without mixing or ducking for source video audio
            audio_clip = _prepare_bgm_audio(audio_plan, total_duration, cleanup_clips)

        if audio_clip is not None:
            final_video = final_video.with_audio(audio_clip)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        enc_cfg = _resolve_encode_settings()
        final_video.write_videofile(
            str(output_path),
            fps=fps,
            codec="libx264",
            audio_codec="aac" if audio_clip is not None else None,
            audio=audio_clip is not None,
            preset=enc_cfg["preset"],
            threads=enc_cfg["threads"],
            ffmpeg_params=enc_cfg["ffmpeg_params"],
            logger=None,
        )
        return total_duration
    finally:
        for clip_obj in reversed(cleanup_clips):
            try:
                clip_obj.close()
            except Exception:
                pass
