from __future__ import annotations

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
    CompositeVideoClip,
    ImageClip,
    VideoClip,
    VideoFileClip,
    concatenate_videoclips,
)
from moviepy.audio.fx import AudioFadeIn, AudioFadeOut, AudioLoop
from moviepy.video.fx import FadeIn, FadeOut, Loop

from ..models import (
    AudioPlan,
    EDLClip,
    EditDecisionList,
    MediaItem,
    MotionType,
    VisionFeatures,
)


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
) -> VideoClip:
    """Trim and frame a video clip to 1080x1920 without spawning an audio reader."""
    raw = VideoFileClip(str(item.file_path), audio=False)
    cleanup_clips.append(raw)
    raw_dur = max(0.1, float(raw.duration or 0.1))
    start = max(0.0, min(edl_clip.start_sec, max(0.0, raw_dur - 0.5)))
    end = min(raw_dur, start + edl_clip.duration_sec)
    if end <= start:
        start = 0.0
        end = raw_dur
    sub = raw.subclipped(start, end)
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
        return comp

    scale = max(target_w / max(sub.w, 1), target_h / max(sub.h, 1))
    resized = sub.resized(scale)
    x1 = max(0, (resized.w - target_w) // 2)
    y1 = max(0, (resized.h - target_h) // 2)
    cropped = resized.cropped(x1=x1, y1=y1, width=target_w, height=target_h).with_duration(
        edl_clip.duration_sec
    )
    cleanup_clips.append(cropped)
    return cropped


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
) -> ImageClip:
    """Render an intro title + subtitle overlay using Pillow RGBA with safe wrapping."""
    img = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    title_font = _load_font(font_path, 64)
    sub_font = _load_font(font_path, 36)
    max_w = target_w - 160

    title_lines = _wrap_text_lines(draw, title, title_font, max_w, max_lines=2)
    sub_lines = _wrap_text_lines(draw, subtitle, sub_font, max_w, max_lines=2) if subtitle else []

    band_h = 120 + len(title_lines) * 78 + len(sub_lines) * 48
    band_top = (target_h - band_h) // 2
    draw.rectangle([(60, band_top), (target_w - 60, band_top + band_h)], fill=(10, 12, 18, 165))

    y = band_top + 52
    for ln in title_lines:
        bb = draw.textbbox((0, 0), ln, font=title_font)
        draw.text(((target_w - (bb[2] - bb[0])) // 2, y), ln, font=title_font, fill=(255, 255, 255, 255))
        y += 78

    if sub_lines:
        y += 10
        for ln in sub_lines:
            bb = draw.textbbox((0, 0), ln, font=sub_font)
            draw.text(((target_w - (bb[2] - bb[0])) // 2, y), ln, font=sub_font, fill=(220, 230, 245, 240))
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
) -> ImageClip:
    """Render a minimal corner pill badge with a vector dot marker (no emoji tofu)."""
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
    draw.rounded_rectangle([(0, 0), (box_w - 1, box_h - 1)], radius=24, fill=(15, 20, 30, 185))
    dot_r = 6
    dot_cy = box_h // 2
    dot_cx = pad_x + dot_r
    draw.ellipse([(dot_cx - dot_r, dot_cy - dot_r), (dot_cx + dot_r, dot_cy + dot_r)], fill=(255, 195, 90, 245))
    draw.text((pad_x + dot_space, pad_y - 2), label_text, font=font, fill=(255, 255, 255, 245))

    return (
        ImageClip(np.asarray(img, dtype=np.uint8))
        .with_start(start_time)
        .with_duration(duration)
        .with_position((48, 120))
        .with_effects([FadeIn(0.25), FadeOut(0.25)])
    )


def _make_caption_overlay(
    caption_text: str,
    target_w: int,
    target_h: int,
    font_path: Optional[Path],
    duration: float,
    start_time: float,
) -> ImageClip:
    """Render a sleek bottom quote caption bar using Pillow RGBA."""
    font = _load_font(font_path, 38)
    max_text_w = target_w - 160
    dummy = Image.new("RGBA", (10, 10))
    d = ImageDraw.Draw(dummy)
    lines = _wrap_text_lines(d, caption_text, font, max_text_w, max_lines=2)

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
    draw.rounded_rectangle([(0, 0), (box_w - 1, box_h - 1)], radius=22, fill=(10, 14, 22, 188))

    y = pad_y - 2
    for ln, lw, lh in zip(lines, line_widths, line_heights):
        x = (box_w - lw) // 2
        draw.text((x, y), ln, font=font, fill=(255, 255, 255, 248))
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
) -> float:
    """Stage 5: Render the final 1080x1920 highlight video with overlays, BGM, and safe cleanup."""
    cleanup_clips: list = []
    video_clips: list[VideoClip] = []
    landmark_overlays: list[ImageClip] = []
    caption_overlays: list[ImageClip] = []

    try:
        current_time = 0.0
        for edl_clip in edl.clips:
            item = media_map.get(edl_clip.media_id)
            if item is None:
                continue
            feat = features_map.get(item.media_id)
            if item.media_type == "video":
                clip = _build_video_subclip(item, edl_clip, target_w, target_h, cleanup_clips)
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
                )
                landmark_overlays.append(badge)
                cleanup_clips.append(badge)
            if edl_clip.caption_text:
                cap = _make_caption_overlay(
                    edl_clip.caption_text,
                    target_w=target_w,
                    target_h=target_h,
                    font_path=font_path,
                    duration=edl_clip.duration_sec,
                    start_time=current_time,
                )
                caption_overlays.append(cap)
                cleanup_clips.append(cap)
            current_time += edl_clip.duration_sec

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
            )
            layers.append(title_clip)
            cleanup_clips.append(title_clip)
        layers.extend(landmark_overlays)
        layers.extend(caption_overlays)

        music_credit = audio_plan.music_credit if audio_plan else ""
        if total_duration >= 2.0 and (edl.credits or music_credit):
            outro_dur = min(2.4, total_duration * 0.3)
            outro_clip = _make_outro_overlay(
                edl.credits,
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
            audio_clip = _prepare_bgm_audio(audio_plan, total_duration, cleanup_clips)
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
