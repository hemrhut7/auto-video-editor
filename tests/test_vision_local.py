from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from auto_video_editor.models import MediaItem
from auto_video_editor.stages.vision import LocalVisionAnalyzer, deduplicate_and_filter


def _save_pattern_image(path: Path, seed: int, blur: bool = False) -> None:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, size=(240, 240, 3), dtype=np.uint8)
    img = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 200, 200], outline=(255, 255, 255), width=4)
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(radius=12))
    img.save(path, format="JPEG", quality=92)


def test_deduplicate_removes_burst_duplicate_and_keeps_sharpest(tmp_path: Path):
    sharp_p = tmp_path / "burst_sharp.jpg"
    blur_p = tmp_path / "burst_blur.jpg"
    distinct_p = tmp_path / "distinct.jpg"

    _save_pattern_image(sharp_p, seed=10, blur=False)
    # Near-identical copy but heavily blurred
    with Image.open(sharp_p) as im:
        im.filter(ImageFilter.GaussianBlur(radius=8)).save(blur_p, format="JPEG")
    _save_pattern_image(distinct_p, seed=99, blur=False)

    items = [
        MediaItem(media_id="m1", file_path=blur_p, media_type="photo", width=240, height=240, thumbnail_path=blur_p),
        MediaItem(media_id="m2", file_path=sharp_p, media_type="photo", width=240, height=240, thumbnail_path=sharp_p),
        MediaItem(media_id="m3", file_path=distinct_p, media_type="photo", width=240, height=240, thumbnail_path=distinct_p),
    ]

    kept, meta = deduplicate_and_filter(items, hamming_threshold=8, min_sharpness=10.0, min_keep=1)
    kept_ids = {m.media_id for m in kept}
    assert "m2" in kept_ids
    assert "m1" not in kept_ids
    assert "m3" in kept_ids

    features = LocalVisionAnalyzer().analyze(kept, meta)
    assert features["m2"].sharpness_score > 10.0
