from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import librosa
import numpy as np

from ..models import AudioPlan, EditDecisionList, MediaItem


def load_audio_mono(audio_path: Path, sr: int = 22050) -> tuple[np.ndarray, int]:
    """
    Load an audio file as a mono float32 numpy array.
    Falls back to decoding via imageio-ffmpeg into a temporary WAV if librosa
    cannot decode MP3 directly on the host OS.
    """
    try:
        y, loaded_sr = librosa.load(str(audio_path), sr=sr, mono=True)
        return y, loaded_sr
    except Exception:
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_wav = Path(tmp.name)
        try:
            cmd = [
                ffmpeg_exe,
                "-y",
                "-i",
                str(audio_path),
                "-ac",
                "1",
                "-ar",
                str(sr),
                "-f",
                "wav",
                str(tmp_wav),
            ]
            subprocess.run(
                cmd,
                check=True,
                timeout=60,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            y, loaded_sr = librosa.load(str(tmp_wav), sr=sr, mono=True)
            return y, loaded_sr
        finally:
            tmp_wav.unlink(missing_ok=True)


def find_climax_window(y: np.ndarray, sr: int, target_duration_sec: float) -> float:
    """
    Use RMS energy curve to locate the highest-energy window of length target_duration_sec.
    Returns the starting timestamp in seconds.
    """
    total_sec = len(y) / sr
    if total_sec <= target_duration_sec:
        return 0.0

    hop_length = 512
    rms = librosa.feature.rms(y=y, hop_length=hop_length)[0]
    frames_per_sec = sr / hop_length
    win_frames = max(1, int(round(target_duration_sec * frames_per_sec)))
    if win_frames >= len(rms):
        return 0.0

    cumsum = np.concatenate(([0.0], np.cumsum(rms, dtype=np.float64)))
    window_sums = cumsum[win_frames:] - cumsum[:-win_frames]
    best_frame = int(np.argmax(window_sums))
    return round(float(best_frame / frames_per_sec), 3)


def snap_durations_to_beats(
    raw_durations: list[float],
    beat_times: list[float],
    target_duration_sec: float,
    min_clip_sec: float = 1.0,
) -> list[float]:
    """
    Snap cumulative clip transition boundaries to the nearest detected audio beat
    while guaranteeing each clip stays >= min_clip_sec and total == target_duration_sec.
    """
    n = len(raw_durations)
    if n == 0:
        return []
    if n == 1:
        return [round(target_duration_sec, 3)]

    total_raw = sum(raw_durations)
    scale = target_duration_sec / max(total_raw, 1e-6)
    scaled = [d * scale for d in raw_durations]
    effective_min = min(min_clip_sec, target_duration_sec / n)

    if not beat_times:
        snapped = [round(max(effective_min, d), 3) for d in scaled]
        diff = round(target_duration_sec - sum(snapped), 3)
        snapped[-1] = round(max(effective_min, snapped[-1] + diff), 3)
        return snapped

    beats_arr = np.asarray(beat_times, dtype=np.float64)
    boundaries = [0.0]
    cumulative = 0.0
    for i in range(n - 1):
        cumulative += scaled[i]
        min_bound = boundaries[-1] + effective_min
        max_bound = target_duration_sec - (n - 1 - i) * effective_min
        if max_bound < min_bound:
            chosen = min_bound
        else:
            nearest_idx = int(np.argmin(np.abs(beats_arr - cumulative)))
            candidate = float(beats_arr[nearest_idx])
            if abs(candidate - cumulative) <= 0.65 and min_bound <= candidate <= max_bound:
                chosen = candidate
            else:
                chosen = min(max(cumulative, min_bound), max_bound)
        boundaries.append(round(chosen, 3))

    boundaries.append(round(target_duration_sec, 3))
    result = [round(max(effective_min, boundaries[i + 1] - boundaries[i]), 3) for i in range(n)]
    return result


def analyze_audio_and_snap_edl(
    edl: EditDecisionList,
    music_path: Path,
    min_clip_sec: float = 1.0,
    music_credit: str = "",
    media_map: Optional[dict[str, MediaItem]] = None,
) -> AudioPlan:
    """Stage 4: Extract highest-energy BGM segment and snap EDL clip cuts to beats."""
    sr = 22050
    y, sr = load_audio_mono(music_path, sr=sr)
    target = edl.target_duration_sec
    bgm_start = find_climax_window(y, sr, target)

    target_samples = max(1, int(round(target * sr)))
    if len(y) == 0:
        beat_times: list[float] = []
    else:
        if len(y) < target_samples:
            repeats = int(np.ceil(target_samples / len(y)))
            segment = np.tile(y, repeats)[:target_samples]
            bgm_start = 0.0
        else:
            max_start_sample = len(y) - target_samples
            start_sample = min(int(round(bgm_start * sr)), max_start_sample)
            bgm_start = round(float(start_sample / sr), 3)
            segment = y[start_sample : start_sample + target_samples]
        _, beat_frames = librosa.beat.beat_track(y=segment, sr=sr)
        beat_times = [round(float(t), 3) for t in librosa.frames_to_time(beat_frames, sr=sr)]

    raw_durations = [c.duration_sec for c in edl.clips]
    cards_total = sum(float(card.duration_sec or 0.0) for card in (edl.story_cards or []))
    maps_total = sum(float(mt.duration_sec or 0.0) for mt in (edl.map_transitions or []))
    clips_target = max(len(edl.clips) * min_clip_sec, target - cards_total - maps_total)
    snapped = snap_durations_to_beats(raw_durations, beat_times, clips_target, min_clip_sec=min_clip_sec)

    for clip, new_dur in zip(edl.clips, snapped):
        if clip.media_type == "video":
            raw_dur = (
                float(media_map[clip.media_id].duration_sec)
                if (media_map and clip.media_id in media_map)
                else 0.0
            )
            if raw_dur > 0.0:
                if raw_dur <= 3.0:
                    clip.start_sec = 0.0
                    clip.end_sec = round(max(0.1, raw_dur), 3)
                    clip.duration_sec = clip.end_sec
                    continue
                max_avail = max(0.1, raw_dur - clip.start_sec)
                capped = min(new_dur, max_avail, 6.0)
                clip.duration_sec = round(max(min(2.0, max_avail), capped), 3)
            else:
                clip.duration_sec = round(min(new_dur, 6.0), 3)
            clip.end_sec = round(clip.start_sec + clip.duration_sec, 3)
        else:
            clip.duration_sec = new_dur

    return AudioPlan(
        music_id=edl.music_id,
        music_path=music_path,
        bgm_start_sec=bgm_start,
        target_duration_sec=target,
        music_credit=music_credit,
        beat_times=beat_times,
        snapped_durations=snapped,
    )
