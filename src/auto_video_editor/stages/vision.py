from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import cv2
import imagehash
import numpy as np
from PIL import Image

from ..models import MediaItem, VisionFeatures


def compute_sharpness(image_path: Path) -> float:
    """Compute Laplacian variance as a sharpness metric."""
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0.0
    return float(cv2.Laplacian(img, cv2.CV_64F).var())


def compute_phash(image_path: Path) -> imagehash.ImageHash:
    """Compute perceptual hash for burst-photo deduplication."""
    with Image.open(image_path) as img:
        return imagehash.phash(img.convert("RGB"))


def _compute_phash_and_sharpness(image_path: Path) -> tuple[str, int, float]:
    """Single-read computation of perceptual hash (hex + int) and Laplacian sharpness."""
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        ph_str = str(imagehash.phash(rgb))
        gray = np.asarray(rgb.convert("L"), dtype=np.uint8)
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var()) if gray.size > 0 else 0.0
    return ph_str, int(ph_str, 16), sharp


def deduplicate_and_filter(
    items: list[MediaItem],
    hamming_threshold: int = 6,
    min_sharpness: float = 15.0,
    min_keep: int = 3,
) -> tuple[list[MediaItem], dict[str, tuple[str, float]]]:
    """
    Deduplicate burst photos using ImageHash and filter out severely blurry frames.
    Videos are always kept; photos are grouped by perceptual similarity and the
    sharpest frame in each burst group is retained.
    """
    if not items:
        return [], {}

    scored: list[tuple[MediaItem, int, float]] = []
    meta_map: dict[str, tuple[str, float]] = {}

    for item in items:
        img_path = item.thumbnail_path or item.file_path
        ph_str, ph_int, sharp = _compute_phash_and_sharpness(img_path)
        scored.append((item, ph_int, sharp))
        meta_map[item.media_id] = (ph_str, sharp)

    kept_groups: list[tuple[MediaItem, int, float]] = []
    for item, ph_int, sharp in scored:
        if item.media_type == "video":
            kept_groups.append((item, ph_int, sharp))
            continue

        matched_idx = None
        for idx, (existing_item, existing_ph, _) in enumerate(kept_groups):
            if existing_item.media_type == "photo" and (ph_int ^ existing_ph).bit_count() <= hamming_threshold:
                matched_idx = idx
                break

        if matched_idx is None:
            kept_groups.append((item, ph_int, sharp))
        elif sharp > kept_groups[matched_idx][2]:
            kept_groups[matched_idx] = (item, ph_int, sharp)

    non_blurry = [
        entry
        for entry in kept_groups
        if entry[0].media_type == "video" or entry[2] >= min_sharpness
    ]

    if len(non_blurry) < min(min_keep, len(kept_groups)):
        kept_groups.sort(key=lambda e: e[2], reverse=True)
        selected = [e[0] for e in kept_groups[: max(min_keep, len(non_blurry))]]
    else:
        selected = [e[0] for e in non_blurry]

    selected.sort(key=lambda m: m.captured_at.timestamp() if m.captured_at else 0.0)
    return selected, meta_map


class VisionAnalyzer(ABC):
    """Abstract base class for Stage 2 feature extraction."""

    @abstractmethod
    def analyze(
        self,
        items: list[MediaItem],
        precomputed: dict[str, tuple[str, float]],
    ) -> dict[str, VisionFeatures]:
        raise NotImplementedError


class LocalVisionAnalyzer(VisionAnalyzer):
    """Offline OpenCV Haar Cascade face + sharpness analyzer."""

    def __init__(self) -> None:
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self._face_cascade = (
            cv2.CascadeClassifier(str(cascade_path)) if cascade_path.exists() else None
        )

    def analyze(
        self,
        items: list[MediaItem],
        precomputed: dict[str, tuple[str, float]],
    ) -> dict[str, VisionFeatures]:
        results: dict[str, VisionFeatures] = {}
        for item in items:
            img_path = item.thumbnail_path or item.file_path
            if item.media_id in precomputed:
                phash_str, sharp = precomputed[item.media_id]
            else:
                phash_str, sharp = "", compute_sharpness(img_path)
            face_count = 0
            focal_x, focal_y = 0.5, 0.5

            if self._face_cascade is not None:
                gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                if gray is not None and gray.size > 0:
                    h, w = gray.shape
                    faces = self._face_cascade.detectMultiScale(
                        gray, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24)
                    )
                    face_count = len(faces)
                    if face_count > 0:
                        cx_sum = sum((x + fw / 2.0) / w for (x, y, fw, fh) in faces)
                        cy_sum = sum((y + fh / 2.0) / h for (x, y, fw, fh) in faces)
                        focal_x = min(max(cx_sum / face_count, 0.1), 0.9)
                        focal_y = min(max(cy_sum / face_count, 0.1), 0.9)

            joy_score = 0.6 if face_count > 0 else 0.0
            norm_sharp = min(sharp / 300.0, 1.0)
            overall = norm_sharp * 0.6 + min(face_count * 0.25, 0.5) + (0.2 if item.media_type == "video" else 0.0)

            results[item.media_id] = VisionFeatures(
                media_id=item.media_id,
                phash=phash_str,
                sharpness_score=round(sharp, 2),
                face_count=face_count,
                joy_score=round(joy_score, 3),
                focal_x=round(focal_x, 3),
                focal_y=round(focal_y, 3),
                landmarks=[],
                labels=["video"] if item.media_type == "video" else ["photo"],
                overall_score=round(overall, 4),
            )
        return results


class GCPVisionAnalyzer(VisionAnalyzer):
    """Google Cloud Vision API batch analyzer (FACE, LANDMARK, LABEL detection)."""

    _LIKELIHOOD_SCORES = {
        0: 0.0,  # UNKNOWN
        1: 0.0,  # VERY_UNLIKELY
        2: 0.2,  # UNLIKELY
        3: 0.5,  # POSSIBLE
        4: 0.8,  # LIKELY
        5: 1.0,  # VERY_LIKELY
    }

    def __init__(
        self,
        batch_size: int = 16,
        max_batch_bytes: int = 6_500_000,
        credentials_path: str | None = None,
    ) -> None:
        self.batch_size = batch_size
        self.max_batch_bytes = max_batch_bytes
        self.credentials_path = credentials_path

    def analyze(
        self,
        items: list[MediaItem],
        precomputed: dict[str, tuple[str, float]],
    ) -> dict[str, VisionFeatures]:
        from google.cloud import vision

        if self.credentials_path and Path(self.credentials_path).exists():
            client = vision.ImageAnnotatorClient.from_service_account_file(self.credentials_path)
        else:
            client = vision.ImageAnnotatorClient()

        features = [
            vision.Feature(type_=vision.Feature.Type.FACE_DETECTION, max_results=10),
            vision.Feature(type_=vision.Feature.Type.LANDMARK_DETECTION, max_results=3),
            vision.Feature(type_=vision.Feature.Type.LABEL_DETECTION, max_results=6),
        ]

        # Build payload-bounded batches (<= batch_size items AND <= max_batch_bytes raw bytes)
        batches: list[list[tuple[MediaItem, tuple[int, int], bytes]]] = []
        cur_batch: list[tuple[MediaItem, tuple[int, int], bytes]] = []
        cur_bytes = 0
        for item in items:
            img_path = item.thumbnail_path or item.file_path
            content = img_path.read_bytes()
            with Image.open(img_path) as im:
                dim = im.size
            if cur_batch and (
                len(cur_batch) >= self.batch_size or cur_bytes + len(content) > self.max_batch_bytes
            ):
                batches.append(cur_batch)
                cur_batch = []
                cur_bytes = 0
            cur_batch.append((item, dim, content))
            cur_bytes += len(content)
        if cur_batch:
            batches.append(cur_batch)

        results: dict[str, VisionFeatures] = {}
        for batch in batches:
            requests = [
                vision.AnnotateImageRequest(
                    image=vision.Image(content=content),
                    features=features,
                )
                for _, _, content in batch
            ]
            response = client.batch_annotate_images(requests=requests)
            for (item, (w, h), _), resp in zip(batch, response.responses):
                phash_str, sharp = precomputed.get(item.media_id, ("", 0.0))
                if resp.error.message:
                    results[item.media_id] = VisionFeatures(
                        media_id=item.media_id,
                        phash=phash_str,
                        sharpness_score=round(sharp, 2),
                        overall_score=round(min(sharp / 300.0, 1.0) * 0.5, 4),
                    )
                    continue

                faces = list(resp.face_annotations)
                face_count = len(faces)
                joy_score = 0.0
                focal_x, focal_y = 0.5, 0.5

                if face_count > 0:
                    joy_vals = [
                        self._LIKELIHOOD_SCORES.get(int(f.joy_likelihood), 0.0)
                        for f in faces
                    ]
                    joy_score = max(joy_vals)
                    xs, ys = [], []
                    for f in faces:
                        verts = f.bounding_poly.vertices
                        if verts:
                            cx = sum(v.x for v in verts) / (len(verts) * max(w, 1))
                            cy = sum(v.y for v in verts) / (len(verts) * max(h, 1))
                            xs.append(cx)
                            ys.append(cy)
                    if xs and ys:
                        focal_x = min(max(sum(xs) / len(xs), 0.1), 0.9)
                        focal_y = min(max(sum(ys) / len(ys), 0.1), 0.9)

                landmarks = [
                    lm.description
                    for lm in resp.landmark_annotations
                    if lm.description
                ]
                labels = [
                    lb.description
                    for lb in resp.label_annotations
                    if lb.description
                ]

                norm_sharp = min(sharp / 300.0, 1.0)
                overall = (
                    norm_sharp * 0.45
                    + joy_score * 0.3
                    + min(face_count * 0.1, 0.2)
                    + (0.15 if landmarks else 0.0)
                    + (0.1 if item.media_type == "video" else 0.0)
                )

                results[item.media_id] = VisionFeatures(
                    media_id=item.media_id,
                    phash=phash_str,
                    sharpness_score=round(sharp, 2),
                    face_count=face_count,
                    joy_score=round(joy_score, 3),
                    focal_x=round(focal_x, 3),
                    focal_y=round(focal_y, 3),
                    landmarks=landmarks,
                    labels=labels,
                    overall_score=round(overall, 4),
                )

        return results
