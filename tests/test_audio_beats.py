from pathlib import Path

import numpy as np
import soundfile as sf

from auto_video_editor.models import EDLClip, EditDecisionList
from auto_video_editor.stages.audio import analyze_audio_and_snap_edl, snap_durations_to_beats


def test_snap_durations_preserves_total_and_min_clip():
    raw = [2.0, 2.0, 2.0, 2.0]
    beats = [0.0, 1.85, 4.1, 6.05, 7.9]
    snapped = snap_durations_to_beats(raw, beats, target_duration_sec=8.0, min_clip_sec=1.0)

    assert len(snapped) == 4
    assert abs(sum(snapped) - 8.0) < 1e-3
    assert all(d >= 1.0 for d in snapped)


def test_audio_climax_window_picks_loud_section(tmp_path: Path):
    sr = 22050
    total_sec = 12
    t = np.linspace(0, total_sec, sr * total_sec, endpoint=False)
    # Quiet first 5s, loud beat pulses from 5s to 11s
    audio = 0.02 * np.sin(2 * np.pi * 220 * t)
    loud_mask = (t >= 5.0) & (t <= 11.0)
    audio[loud_mask] = 0.7 * np.sin(2 * np.pi * 440 * t[loud_mask])
    # Add periodic impulses at 120 BPM (every 0.5s)
    for beat_t in np.arange(0.5, total_sec, 0.5):
        idx = int(beat_t * sr)
        audio[idx : idx + 200] += 0.25

    wav_path = tmp_path / "synthetic_bgm.wav"
    sf.write(str(wav_path), audio.astype(np.float32), sr)

    edl = EditDecisionList(
        title="Test",
        music_id="test_bgm",
        target_duration_sec=5.0,
        clips=[
            EDLClip(media_id="m1", duration_sec=2.5),
            EDLClip(media_id="m2", duration_sec=2.5),
        ],
    )
    plan = analyze_audio_and_snap_edl(edl, wav_path, min_clip_sec=1.0)
    assert 4.0 <= plan.bgm_start_sec <= 6.5
    assert abs(sum(c.duration_sec for c in edl.clips) - 5.0) < 1e-2
