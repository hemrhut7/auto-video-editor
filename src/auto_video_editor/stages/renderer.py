from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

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
from moviepy.video.fx import FadeIn, FadeOut, Loop

from ..models import (
    AudioPlan,
    EDLClip,
    EditDecisionList,
    MapTransition,
    MediaItem,
    MotionType,
    StoryCard,
    VisionFeatures,
)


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


def _build_video_subclip(
    item: MediaItem,
    edl_clip: EDLClip,
    target_w: int,
    target_h: int,
    cleanup_clips: list,
) -> tuple[VideoClip, Optional[object]]:
    """Trim and frame a video clip to 1080x1920, preserving optional original audio for ducking."""
    try:
        raw = VideoFileClip(str(item.file_path), audio=True)
    except Exception:
        raw = VideoFileClip(str(item.file_path), audio=False)
    cleanup_clips.append(raw)
    raw_dur = max(0.1, float(raw.duration or 0.1))
    start = max(0.0, min(edl_clip.start_sec, max(0.0, raw_dur - 0.5)))
    end = min(raw_dur, start + edl_clip.duration_sec)
    if end <= start:
        start = 0.0
        end = raw_dur
    sub = raw.subclipped(start, end)
    extracted_audio = None
    if getattr(sub, "audio", None) is not None:
        try:
            a_dur = min(edl_clip.duration_sec, float(sub.audio.duration or edl_clip.duration_sec))
            if a_dur > 0.05:
                fade_d = min(0.15, a_dur * 0.25)
                vid_audio = sub.audio.subclipped(0, a_dur).with_effects(
                    [MultiplyVolume(0.85), AudioFadeIn(fade_d), AudioFadeOut(fade_d)]
                )
                cleanup_clips.append(vid_audio)
                extracted_audio = vid_audio
        except Exception:
            extracted_audio = None
    sub = sub.without_audio()
    if sub.duration < edl_clip.duration_sec - 0.05:
        sub = sub.with_effects([Loop(duration=edl_clip.duration_sec)])
    sub = sub.with_duration(edl_clip.duration_sec)

    if item.is_landscape:
        scale = (target_w * 0.96) / max(sub.w, 1)
        resized = sub.resized(scale)
        comp = CompositeVideoClip(
            [resized.with_position("center")],
            size=(target_w, target_h),
            bg_color=(14, 14, 18),
        ).with_duration(edl_clip.duration_sec)
        cleanup_clips.append(comp)
        return comp, extracted_audio

    scale = max(target_w / max(sub.w, 1), target_h / max(sub.h, 1))
    resized = sub.resized(scale)
    x1 = max(0, (resized.w - target_w) // 2)
    y1 = max(0, (resized.h - target_h) // 2)
    cropped = resized.cropped(x1=x1, y1=y1, width=target_w, height=target_h).with_duration(
        edl_clip.duration_sec
    )
    cleanup_clips.append(cropped)
    return cropped, extracted_audio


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
    label_text = f"任務大賞｜{award_text.strip()}"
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
    return Image.fromarray(arr, mode="RGB")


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


def _make_map_transition_clip(
    transition: MapTransition,
    handdrawn_map_path: Path,
    bounds: dict[str, float],
    target_w: int,
    target_h: int,
    font_path: Optional[Path],
    palette: Optional[dict] = None,
) -> VideoClip:
    """Render a 1.8s animated route transition on the trip's handdrawn map."""
    pal = palette or _resolve_theme_palette()
    with Image.open(handdrawn_map_path) as raw_map:
        map_img = raw_map.convert("RGB")
    mw, mh = map_img.size

    west, east = float(bounds["west"]), float(bounds["east"])
    south, north = float(bounds["south"]), float(bounds["north"])
    lon_span = max(east - west, 1e-6)
    lat_span = max(north - south, 1e-6)

    def _geo_to_px(lat: float, lng: float) -> tuple[float, float]:
        px = ((lng - west) / lon_span) * mw
        py = ((north - lat) / lat_span) * mh
        return (min(max(px, 0.0), mw - 1.0), min(max(py, 0.0), mh - 1.0))

    x1_m, y1_m = _geo_to_px(transition.from_lat, transition.from_lng)
    x2_m, y2_m = _geo_to_px(transition.to_lat, transition.to_lng)

    # Compute portrait crop window covering both points with generous padding
    aspect = target_w / max(target_h, 1)
    dx = abs(x2_m - x1_m)
    dy = abs(y2_m - y1_m)
    crop_w = max(dx * 2.1, mw * 0.36)
    crop_h = max(dy * 2.1, crop_w / aspect)
    crop_w = max(crop_w, crop_h * aspect)
    if crop_w > mw:
        crop_w = float(mw)
        crop_h = min(float(mh), crop_w / aspect)
    if crop_h > mh:
        crop_h = float(mh)
        crop_w = min(float(mw), crop_h * aspect)

    cx = (x1_m + x2_m) / 2.0
    cy = (y1_m + y2_m) / 2.0
    left = min(max(cx - crop_w / 2.0, 0.0), max(0.0, mw - crop_w))
    top = min(max(cy - crop_h / 2.0, 0.0), max(0.0, mh - crop_h))

    cropped = map_img.crop((int(left), int(top), int(left + crop_w), int(top + crop_h)))
    base_canvas = cropped.resize((target_w, target_h), Image.Resampling.LANCZOS)
    # Subtle darken for crisp route contrast
    base_arr = (np.asarray(base_canvas, dtype=np.float32) * 0.86).astype(np.uint8)
    base_rgba = Image.fromarray(base_arr, mode="RGB").convert("RGBA")

    sx = target_w / max(crop_w, 1.0)
    sy = target_h / max(crop_h, 1.0)
    p1 = ((x1_m - left) * sx, (y1_m - top) * sy)
    p2 = ((x2_m - left) * sx, (y2_m - top) * sy)

    # Pre-render static bottom route label pill
    label_font = _load_font(font_path, 34)
    if transition.from_label and transition.to_label and transition.from_label != transition.to_label:
        route_text = f"{transition.from_label} ➔ {transition.to_label} · {transition.distance_km:.0f} km"
    elif transition.to_label:
        route_text = f"前往 {transition.to_label} · {transition.distance_km:.0f} km"
    else:
        route_text = f"旅途移動 · {transition.distance_km:.0f} km"

    static_layer = base_rgba.copy()
    sdraw = ImageDraw.Draw(static_layer)
    bb = sdraw.textbbox((0, 0), route_text, font=label_font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    pad_x, pad_y = 34, 18
    box_w = min(target_w - 80, tw + pad_x * 2)
    box_h = th + pad_y * 2
    bx = (target_w - box_w) // 2
    by = target_h - 240 - box_h
    sdraw.rounded_rectangle(
        [(bx, by), (bx + box_w, by + box_h)],
        radius=24,
        fill=pal["pill_rgba"],
        outline=pal["accent_rgba"],
        width=2,
    )
    sdraw.text((bx + (box_w - tw) // 2, by + pad_y - 2), route_text, font=label_font, fill=pal["text_rgba"])

    dur = max(1.2, float(transition.duration_sec or 1.8))
    accent_rgb = pal["accent_rgb"]

    def _make_frame(t: float) -> np.ndarray:
        raw_p = min(max((t - 0.15) / max(dur - 0.35, 0.2), 0.0), 1.0)
        prog = 0.5 - 0.5 * math.cos(math.pi * raw_p)
        frame = static_layer.copy()
        draw = ImageDraw.Draw(frame)

        cur_x = p1[0] + (p2[0] - p1[0]) * prog
        cur_y = p1[1] + (p2[1] - p1[1]) * prog

        # Subtle full preview track + bright progressive active track
        draw.line([p1, p2], fill=(255, 255, 255, 95), width=6)
        draw.line([p1, (cur_x, cur_y)], fill=(*accent_rgb, 245), width=10)

        # Start marker (A)
        draw.ellipse([(p1[0] - 13, p1[1] - 13), (p1[0] + 13, p1[1] + 13)], fill=(255, 255, 255, 240), outline=(*accent_rgb, 255), width=4)
        # Destination marker (B)
        end_r = 16 if prog >= 0.95 else 11
        draw.ellipse([(p2[0] - end_r, p2[1] - end_r), (p2[0] + end_r, p2[1] + end_r)], fill=(*accent_rgb, 235), outline=(255, 255, 255, 245), width=3)
        # Moving glowing head
        draw.ellipse([(cur_x - 20, cur_y - 20), (cur_x + 20, cur_y + 20)], fill=(*accent_rgb, 95))
        draw.ellipse([(cur_x - 11, cur_y - 11), (cur_x + 11, cur_y + 11)], fill=(255, 255, 255, 255))

        return np.asarray(frame.convert("RGB"), dtype=np.uint8)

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
        [AudioFadeIn(min(0.6, total_duration * 0.1)), AudioFadeOut(min(1.5, total_duration * 0.2))]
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
) -> float:
    """Stage 5: Render the final 1080x1920 highlight video with trip theme colors, story cards, map transitions, award badges, and ducked BGM."""
    palette = _resolve_theme_palette(theme_primary_color, theme_bg_color)
    cleanup_clips: list = []
    video_clips: list[VideoClip] = []
    landmark_overlays: list[ImageClip] = []
    award_overlays: list[ImageClip] = []
    caption_overlays: list[ImageClip] = []
    video_audio_tracks: list = []
    duck_intervals: list[tuple[float, float]] = []

    cards_by_index: dict[int, list[StoryCard]] = {}
    for card in (edl.story_cards or []):
        cards_by_index.setdefault(int(card.after_clip_index), []).append(card)

    maps_by_index: dict[int, list[MapTransition]] = {}
    has_valid_map = bool(
        handdrawn_map_path and Path(handdrawn_map_path).is_file() and handdrawn_map_bounds
    )
    if has_valid_map:
        for mt in (edl.map_transitions or []):
            maps_by_index.setdefault(int(mt.after_clip_index), []).append(mt)

    try:
        current_time = 0.0

        def _append_interludes_at(idx_key: int) -> None:
            nonlocal current_time
            for mt in maps_by_index.get(idx_key, []):
                map_clip = _make_map_transition_clip(
                    mt,
                    handdrawn_map_path=Path(handdrawn_map_path),
                    bounds=handdrawn_map_bounds,
                    target_w=target_w,
                    target_h=target_h,
                    font_path=font_path,
                    palette=palette,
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
                clip, vid_audio = _build_video_subclip(item, edl_clip, target_w, target_h, cleanup_clips)
                if vid_audio is not None:
                    positioned_audio = vid_audio.with_start(current_time)
                    cleanup_clips.append(positioned_audio)
                    video_audio_tracks.append(positioned_audio)
                    duck_intervals.append((current_time, current_time + float(vid_audio.duration)))
            else:
                clip = _build_ken_burns_photo_clip(item, edl_clip, feat, target_w, target_h)
                cleanup_clips.append(clip)

            video_clips.append(clip)
            if edl_clip.landmark_label:
                badge = _make_landmark_badge(
                    edl_clip.landmark_label,
                    target_w=target_w,
                    font_path=font_path,
                    duration=edl_clip.duration_sec,
                    start_time=current_time,
                    palette=palette,
                )
                landmark_overlays.append(badge)
                cleanup_clips.append(badge)
            if edl_clip.award_badge:
                award = _make_award_badge(
                    edl_clip.award_badge,
                    target_w=target_w,
                    font_path=font_path,
                    duration=edl_clip.duration_sec,
                    start_time=current_time,
                    palette=palette,
                )
                award_overlays.append(award)
                cleanup_clips.append(award)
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

        # Append any interludes whose after_clip_index exceeded valid_clip_idx
        extra_keys = sorted((set(cards_by_index.keys()) | set(maps_by_index.keys())) - set(range(0, valid_clip_idx + 1)))
        for idx_key in extra_keys:
            _append_interludes_at(idx_key)

        if not video_clips:
            raise ValueError("No valid clips available to render highlight video.")

        base_video = concatenate_videoclips(video_clips, method="compose")
        cleanup_clips.append(base_video)
        total_duration = float(base_video.duration)

        layers: list[VideoClip] = [base_video]
        if edl.title:
            intro_dur = min(2.4, total_duration * 0.45)
            title_clip = _make_title_overlay(
                edl.title,
                edl.subtitle,
                target_w=target_w,
                target_h=target_h,
                font_path=font_path,
                duration=intro_dur,
                palette=palette,
            )
            layers.append(title_clip)
            cleanup_clips.append(title_clip)
        layers.extend(landmark_overlays)
        layers.extend(award_overlays)
        layers.extend(caption_overlays)

        music_credit = audio_plan.music_credit if audio_plan else ""
        if total_duration >= 2.0 and music_credit:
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
        final_video = final_video.with_effects([FadeOut(min(0.8, total_duration * 0.15))])
        cleanup_clips.append(final_video)

        audio_clip = None
        if audio_plan and audio_plan.music_path.exists():
            bgm_audio = _prepare_bgm_audio(audio_plan, total_duration, cleanup_clips)
            if video_audio_tracks:
                ducked_bgm = _apply_bgm_ducking(bgm_audio, duck_intervals)
                cleanup_clips.append(ducked_bgm)
                audio_clip = CompositeAudioClip([ducked_bgm, *video_audio_tracks]).with_duration(total_duration)
                cleanup_clips.append(audio_clip)
            else:
                audio_clip = bgm_audio
        elif video_audio_tracks:
            audio_clip = CompositeAudioClip(video_audio_tracks).with_duration(total_duration)
            cleanup_clips.append(audio_clip)

        if audio_clip is not None:
            final_video = final_video.with_audio(audio_clip)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        final_video.write_videofile(
            str(output_path),
            fps=fps,
            codec="libx264",
            audio_codec="aac" if audio_clip is not None else None,
            audio=audio_clip is not None,
            preset="medium",
            threads=4,
            logger=None,
        )
        return total_duration
    finally:
        for clip_obj in reversed(cleanup_clips):
            try:
                clip_obj.close()
            except Exception:
                pass
