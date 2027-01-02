from __future__ import annotations

import math
import subprocess
import time
from pathlib import Path
from typing import Optional

from ..config import DEFAULT_GEMINI_FALLBACK_CHAIN
from ..models import MediaItem, VideoSegmentRecommendation, VisionFeatures


DEFAULT_VIDEO_MIN_SEC = 0.5
DEFAULT_VIDEO_MAX_SEC = 6.0
DEFAULT_STATIC_SCENERY_MAX_SEC = 2.8
DEFAULT_VIDEO_FALLBACK_SEC = 4.5
_THINKING_LOW_MODELS = ("gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash")


def is_retryable_gemini_error(exc: Exception) -> bool:
    """Return True if a Gemini SDK exception represents transient HTTP 503 or 429."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code in (429, 503):
        return True
    msg = str(exc).lower()
    markers = (
        "503",
        "429",
        "unavailable",
        "resource_exhausted",
        "high demand",
        "overloaded",
        "rate limit",
        "too many requests",
    )
    return any(m in msg for m in markers)


def compute_fallback_video_segment(
    duration_sec: float,
    min_sec: float = DEFAULT_VIDEO_MIN_SEC,
    max_sec: float = DEFAULT_VIDEO_MAX_SEC,
    default_sec: float = DEFAULT_VIDEO_FALLBACK_SEC,
) -> tuple[float, float]:
    """Deterministic centered fallback segment (or full clip if shorter than min_sec)."""
    dur = float(duration_sec or 0.0)
    if dur <= 0.0:
        return 0.0, 0.1
    if dur <= min_sec:
        return 0.0, round(max(0.1, dur), 3)
    seg_len = min(dur, max(min_sec, min(max_sec, default_sec)))
    start = max(0.0, (dur - seg_len) / 2.0)
    return round(start, 3), round(min(dur, start + seg_len), 3)


def clamp_video_segment(
    start_sec: float,
    end_sec: float,
    duration_sec: float,
    min_sec: float = DEFAULT_VIDEO_MIN_SEC,
    max_sec: float = DEFAULT_VIDEO_MAX_SEC,
) -> tuple[float, float]:
    """Clamp [start_sec, end_sec] to [min_sec, max_sec], or full duration when < min_sec."""
    dur = float(duration_sec or 0.0)
    if dur <= 0.0:
        return 0.0, 0.1
    if dur <= min_sec:
        return 0.0, round(max(0.1, dur), 3)

    if not (math.isfinite(start_sec) and math.isfinite(end_sec)) or end_sec <= start_sec:
        return compute_fallback_video_segment(dur, min_sec=min_sec, max_sec=max_sec)

    raw_start = max(0.0, float(start_sec))
    raw_len = float(end_sec) - float(start_sec)
    seg_len = min(max(raw_len, min_sec), min(max_sec, dur))
    start = max(0.0, min(raw_start, dur - seg_len))
    end = min(dur, start + seg_len)
    return round(start, 3), round(end, 3)


class VideoSegmentSelector:
    """Stage 2d: Watch preview MP4 clips via Gemini to select 3-6s highlight segments."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-4-hydrogen",
        fallback_models: Optional[list[str]] = None,
        retry_delay_sec: float = 2.0,
        max_retries: int = 1,
        max_preview_bytes: int = 16 * 1024 * 1024,
    ) -> None:
        self.api_key = api_key
        chain = [model_name] + (
            fallback_models if fallback_models is not None else DEFAULT_GEMINI_FALLBACK_CHAIN
        )
        self.model_chain: list[str] = list(dict.fromkeys(chain))
        self.retry_delay_sec = max(0.0, float(retry_delay_sec))
        self.max_retries = max(0, int(max_retries))
        self.max_preview_bytes = int(max_preview_bytes)
        self.last_model_used: str = ""

    def _transcode_preview(self, video_path: Path, out_path: Path) -> Optional[Path]:
        """Transcode source video into lightweight <=360p 10fps preview MP4 for Gemini upload."""
        if not video_path.exists():
            return None
        try:
            import imageio_ffmpeg

            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            vf = "scale='if(lte(iw,ih),360,-2)':'if(lte(iw,ih),-2,360)',fps=10"
            cmd = [
                ffmpeg_exe,
                "-y",
                "-i",
                str(video_path),
                "-vf",
                vf,
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "32",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-ac",
                "1",
                "-b:a",
                "48k",
                "-movflags",
                "+faststart",
                str(out_path),
            ]
            subprocess.run(
                cmd,
                check=True,
                timeout=90,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if out_path.is_file() and 0 < out_path.stat().st_size <= self.max_preview_bytes:
                return out_path
        except Exception as exc:
            print(f"[VideoSelector] preview transcode skipped for {video_path.name}: {exc}")
        return None

    def _select_one(self, item: MediaItem, preview_dir: Path) -> tuple[float, float, str, bool]:
        dur = float(item.duration_sec or 0.0)
        if dur <= 2.0:
            start, end = compute_fallback_video_segment(dur, min_sec=dur)
            return start, end, "short_clip_full", False

        preview_path = self._transcode_preview(item.file_path, preview_dir / f"{item.media_id}_preview.mp4")
        if not preview_path or not self.api_key:
            start, end = compute_fallback_video_segment(dur)
            return start, end, "", False

        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.api_key)
        video_bytes = preview_path.read_bytes()
        prompt = (
            f"你是一位專業旅遊短影音剪輯師。這支原始影片總長為 {dur:.2f} 秒。\n"
            f"請看完完整畫面與聲音後，挑出最適合剪進旅遊精華短片的「單一連續精彩片段」：\n"
            f"1. 判斷此影片是否屬於「固定位置靜態風景拍攝」（is_static_scenery=true：鏡頭幾乎固定不動、畫面以靜態風景／建築為主、沒有明顯人物互動、動作或運鏡變化）。\n"
            f"2. 若 is_static_scenery=true，請挑選最穩定的 2.0～2.8 秒短區間（比照片略長即可，不超過 2.8 秒）；若為人物互動、動作或有明顯運鏡變化（is_static_scenery=false），不設強制最短秒數、最長不超過 6.0 秒（且 start_sec >= 0、end_sec <= {dur:.2f}）。\n"
            f"3. 優先選擇有清楚人物笑聲互動、風景展開、招牌動作或美食特寫的穩定區間，避開劇烈晃動、對焦失敗或黑屏。\n"
            f"4. 回傳 JSON：start_sec, end_sec, is_static_scenery 與簡短繁體中文 highlight_reason（<= 30 字）。"
        )
        contents = [
            prompt,
            types.Part.from_bytes(data=video_bytes, mime_type="video/mp4"),
        ]

        for candidate_model in self.model_chain:
            for attempt in range(self.max_retries + 1):
                try:
                    cfg_kwargs: dict = {
                        "response_mime_type": "application/json",
                        "response_schema": VideoSegmentRecommendation,
                        "temperature": 0.2,
                    }
                    if candidate_model in _THINKING_LOW_MODELS and hasattr(types, "ThinkingConfig"):
                        cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="low")
                    try:
                        gen_cfg = types.GenerateContentConfig(**cfg_kwargs)
                    except TypeError:
                        cfg_kwargs.pop("thinking_config", None)
                        gen_cfg = types.GenerateContentConfig(**cfg_kwargs)

                    resp = client.models.generate_content(
                        model=candidate_model,
                        contents=contents,
                        config=gen_cfg,
                    )
                    parsed = getattr(resp, "parsed", None)
                    if isinstance(parsed, VideoSegmentRecommendation):
                        rec = parsed
                    else:
                        rec = VideoSegmentRecommendation.model_validate_json(resp.text)
                    is_static = bool(getattr(rec, "is_static_scenery", False))
                    max_cap = DEFAULT_STATIC_SCENERY_MAX_SEC if is_static else DEFAULT_VIDEO_MAX_SEC
                    start, end = clamp_video_segment(rec.start_sec, rec.end_sec, dur, max_sec=max_cap)
                    self.last_model_used = candidate_model
                    return start, end, str(rec.highlight_reason or "").strip()[:80], is_static
                except Exception as exc:
                    if is_retryable_gemini_error(exc) and attempt < self.max_retries:
                        print(
                            f"[VideoSelector] {candidate_model} hit transient error ({exc}); "
                            f"retrying in {self.retry_delay_sec:.1f}s..."
                        )
                        if self.retry_delay_sec > 0:
                            time.sleep(self.retry_delay_sec)
                        continue
                    print(f"[VideoSelector] {candidate_model} failed ({type(exc).__name__}: {exc}), falling back...")
                    break

        start, end = compute_fallback_video_segment(dur)
        return start, end, "", False

    def analyze_videos(
        self,
        items: list[MediaItem],
        features: dict[str, VisionFeatures],
        tmp_dir: Path,
    ) -> None:
        """Populate recommended_start_sec / recommended_end_sec for video items (fail-open)."""
        preview_dir = tmp_dir / "video_previews"
        for item in items:
            if item.media_type != "video":
                continue
            feat = features.get(item.media_id)
            if feat is None:
                feat = VisionFeatures(media_id=item.media_id)
                features[item.media_id] = feat
            start, end, reason, is_static = self._select_one(item, preview_dir)
            feat.recommended_start_sec = start
            feat.recommended_end_sec = end
            feat.video_highlight_reason = reason
            feat.video_is_static_scenery = is_static
