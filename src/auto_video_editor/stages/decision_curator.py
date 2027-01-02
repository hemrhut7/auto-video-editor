from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Optional

from PIL import Image, ImageOps

from ..models import MediaItem, PhotoCategory, VisionFeatures


DECISION_MODEL = "gemini-decision-2"
DECISION_FALLBACK_MODEL = "gemini-decision-1"
DECISION_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/decisions"
DEFAULT_MEMORABLE_THRESHOLD = 0.45

CATEGORY_WEIGHTS: dict[str, dict[str, float]] = {
    "people": {
        "composition_aesthetics": 0.35,
        "human_emotion": 0.20,
        "travel_representativeness": 0.45,
    },
    "scenic": {
        "composition_aesthetics": 0.50,
        "travel_representativeness": 0.50,
    },
    "food": {
        "composition_aesthetics": 0.45,
        "travel_representativeness": 0.55,
    },
}

RATIO_PROFILES: dict[str, float] = {
    "ratio_people_heavy": 0.30,
    "ratio_balanced": 0.50,
    "ratio_scenic_heavy": 0.70,
}

_SCORE_DIM_SPECS: dict[str, dict[str, Any]] = {
    "composition_aesthetics": {
        "instructions": (
            "Evaluate framing, composition balance, lighting, color harmony, and visual clarity "
            "for a travel highlight video."
        ),
        "criteria": [
            "Very cluttered, off-balance, poorly lit, or severely blurry/unusable.",
            "Plain snapshot with weak framing, harsh shadows, or minor softness.",
            "Clean, well-exposed travel photo with decent framing.",
            "Strong composition, pleasing light, clean subject separation, crisp details.",
            "Exceptional visual storytelling, balanced framing, striking light and color.",
        ],
    },
    "human_emotion": {
        "instructions": (
            "Evaluate human facial expression, energy, warmth, and candid interaction among travelers. "
            "If no people appear, give 0."
        ),
        "criteria": [
            "No visible human expression, awkward backs turned, or tense/closed eyes.",
            "Neutral or stiff posed expression without strong emotion.",
            "Pleasant smile or relaxed candid moment.",
            "Warm, expressive laughter or natural group chemistry.",
            "Infectious joy, vivid candid emotion, or unforgettable celebratory moment.",
        ],
    },
    "travel_representativeness": {
        "instructions": (
            "Evaluate how strongly the image represents the destination's iconic scenery, "
            "local culture, landmarks, or appetizing food/experience."
        ),
        "criteria": [
            "Generic indoor background, random floor/wall, receipt, or unidentifiable scene.",
            "Weak destination cue or ordinary everyday snapshot.",
            "Recognizable travel spot, local street vibe, or appealing meal.",
            "Memorable landmark, rich seasonal scenery, or standout local culinary dish.",
            "Signature hero shot capturing the essence of the trip and destination.",
        ],
    },
}


def build_curation_questions() -> dict[str, Any]:
    """Build the 6-question schema for per-photo gemini-decision-2 curation."""
    questions: dict[str, Any] = {
        "is_memorable_travel_photo": {
            "type": "noul",
            "instructions": (
                "Is this image a genuine, memorable travel scene worth featuring in a trip highlight video "
                "(scenery, landmarks, companions, food, culture, or candid travel moments)? "
                "Respond negatively for receipts, invoices, transit timetables, phone screenshots, "
                "pure text signs, ticket stubs, or accidental pocket/floor shots."
            ),
        },
        "is_people_photo": {
            "type": "noul",
            "instructions": (
                "Are people, travelers, portraits, or a group selfie the primary subject of this image?"
            ),
        },
        "is_food_photo": {
            "type": "noul",
            "instructions": (
                "Is food, a restaurant meal, street snack, dessert, or drink the primary subject of this image "
                "(and not primarily a portrait of people)?"
            ),
        },
    }
    for key, spec in _SCORE_DIM_SPECS.items():
        questions[key] = {
            "type": "score",
            "instructions": spec["instructions"],
            "criteria": spec["criteria"],
        }
    return questions


def classify_and_score_answers(
    answers: Optional[dict[str, Any]],
    memorable_threshold: float = DEFAULT_MEMORABLE_THRESHOLD,
) -> dict[str, Any]:
    """Classify a single photo and compute its category-weighted score (0-100)."""
    if not isinstance(answers, dict) or not answers:
        return {
            "scored": False,
            "memorable_prob": None,
            "photo_category": "",
            "decision_score": None,
            "dim_scores": {},
        }

    raw_memorable = answers.get("is_memorable_travel_photo", {}).get("noul")
    memorable_prob: Optional[float] = None
    if raw_memorable is not None:
        try:
            val = float(raw_memorable)
            if val == val:  # non-NaN
                memorable_prob = round(min(max(val, 0.0), 1.0), 4)
        except (TypeError, ValueError):
            memorable_prob = None

    raw_people = answers.get("is_people_photo", {}).get("noul")
    raw_food = answers.get("is_food_photo", {}).get("noul")
    try:
        people_prob = float(raw_people) if raw_people is not None else 0.0
    except (TypeError, ValueError):
        people_prob = 0.0
    try:
        food_prob = float(raw_food) if raw_food is not None else 0.0
    except (TypeError, ValueError):
        food_prob = 0.0

    dim_scores: dict[str, float] = {}
    dim_normalized: dict[str, float] = {}
    for key in _SCORE_DIM_SPECS:
        raw_score = answers.get(key, {}).get("score")
        try:
            num = float(raw_score)
            if num == num:
                clamped = min(max(num, 0.0), 4.0)
                pct = round((clamped / 4.0) * 100.0, 1)
                dim_scores[key] = pct
                dim_normalized[key] = pct
        except (TypeError, ValueError):
            continue

    if memorable_prob is not None and memorable_prob < memorable_threshold:
        photo_category: PhotoCategory = "junk"
    elif people_prob >= 0.5:
        photo_category = "people"
    elif food_prob >= 0.5:
        photo_category = "food"
    else:
        photo_category = "scenic"

    if photo_category == "junk":
        return {
            "scored": True,
            "memorable_prob": memorable_prob,
            "photo_category": "junk",
            "decision_score": 0.0,
            "dim_scores": dim_scores,
        }

    weights = CATEGORY_WEIGHTS[photo_category]
    weighted_sum = 0.0
    weight_total = 0.0
    for dim_key, weight in weights.items():
        if dim_key in dim_normalized:
            weighted_sum += dim_normalized[dim_key] * weight
            weight_total += weight

    decision_score = round(weighted_sum / weight_total, 1) if weight_total > 0 else None
    return {
        "scored": decision_score is not None or memorable_prob is not None,
        "memorable_prob": memorable_prob,
        "photo_category": photo_category,
        "decision_score": decision_score,
        "dim_scores": dim_scores,
    }


def build_ratio_questions(pool_summary: str) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Build text-only Stage 2c-2 ratio recommendation request for gemini-decision-2."""
    input_items = [{"type": "text", "text": pool_summary}]
    questions = {
        "ratio_people_heavy": {
            "type": "noul",
            "instructions": (
                "Based on the pool composition and quality averages, is a people-focused highlight ratio "
                "(approx. 30% scenic / 70% people) the best fit for this trip reel?"
            ),
        },
        "ratio_balanced": {
            "type": "noul",
            "instructions": (
                "Based on the pool composition and quality averages, is a balanced highlight ratio "
                "(approx. 50% scenic & food / 50% people) the best fit for this trip reel?"
            ),
        },
        "ratio_scenic_heavy": {
            "type": "noul",
            "instructions": (
                "Based on the pool composition and quality averages, is a scenic-focused highlight ratio "
                "(approx. 70% scenic & food / 30% people) the best fit for this trip reel?"
            ),
        },
    }
    return input_items, questions


class DecisionCurator:
    """Two-stage travel highlight photo curator backed by gemini-decision-2."""

    def __init__(
        self,
        api_key: str,
        memorable_threshold: float = DEFAULT_MEMORABLE_THRESHOLD,
        concurrency: int = 2,
        timeout_sec: float = 20.0,
        retry_delay_sec: float = 1.5,
        request_fn: Optional[Callable[[dict[str, Any]], tuple[int, Any]]] = None,
        fallback_api_key: Optional[str] = None,
    ) -> None:
        self.api_key = api_key
        clean_fallback = str(fallback_api_key or "").strip()
        self.fallback_api_key: Optional[str] = clean_fallback if (clean_fallback and clean_fallback != api_key) else None
        self._tiers: list[tuple[str, str, str]] = (
            [
                (DECISION_MODEL, self.api_key, "free-d2"),
                (DECISION_FALLBACK_MODEL, self.api_key, "free-d1"),
                (DECISION_MODEL, self.fallback_api_key, "paid-d2"),
            ]
            if self.fallback_api_key
            else [(DECISION_MODEL, self.api_key, "primary-d2")]
        )
        self._tier_idx = 0
        self._fallback_lock = threading.Lock()
        self.memorable_threshold = float(memorable_threshold)
        self.concurrency = max(1, int(concurrency))
        self.timeout_sec = float(timeout_sec)
        self.retry_delay_sec = float(retry_delay_sec)
        self._request_fn = request_fn

    def _encode_thumbnail_jpeg(self, image_path: Path, max_dim: int = 768) -> Optional[str]:
        """Resize image to <= max_dim and encode as RGB JPEG base64 string."""
        try:
            with Image.open(image_path) as raw_img:
                img = ImageOps.exif_transpose(raw_img).convert("RGB")
                if max(img.size) > max_dim:
                    img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=82)
                return base64.b64encode(buf.getvalue()).decode("ascii")
        except Exception:
            return None

    def _get_active_tier(self) -> tuple[int, str, str, str]:
        with self._fallback_lock:
            idx = self._tier_idx
            model, key, label = self._tiers[idx]
            return idx, model, key, label

    def _advance_tier(self, failed_idx: int) -> bool:
        with self._fallback_lock:
            if self._tier_idx > failed_idx:
                return True
            if self._tier_idx + 1 >= len(self._tiers):
                return False
            prev_label = self._tiers[self._tier_idx][2]
            self._tier_idx += 1
            next_model, _next_key, next_label = self._tiers[self._tier_idx]
            print(
                f"[DecisionCurator] 429 rate limit hit on {prev_label}; "
                f"falling back to {next_model} ({next_label})."
            )
            return True

    def _send_http_post(self, payload: dict[str, Any], *, api_key: Optional[str] = None) -> tuple[int, Any]:
        if self._request_fn is not None:
            return self._request_fn(payload)
        effective_key = api_key or self.api_key
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            DECISION_ENDPOINT,
            data=body,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": effective_key,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                raw_text = resp.read().decode("utf-8")
                return resp.status, json.loads(raw_text)
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:160]
            except Exception:
                pass
            return exc.code, err_body
        except Exception as exc:
            return 0, str(exc)

    def _call_decision_api(
        self,
        input_items: list[dict[str, Any]],
        questions: dict[str, Any],
    ) -> Optional[dict[str, Any]]:
        status, data = 0, ""
        active_model, active_key = DECISION_MODEL, self.api_key
        while True:
            tier_idx, active_model, active_key, _label = self._get_active_tier()
            payload = {
                "model": active_model,
                "input": input_items,
                "questions": questions,
            }
            status, data = self._send_http_post(payload, api_key=active_key)
            if status == 429 and self._advance_tier(tier_idx):
                continue
            break
        if status in (429, 503):
            if self.retry_delay_sec > 0:
                time.sleep(self.retry_delay_sec)
            payload = {
                "model": active_model,
                "input": input_items,
                "questions": questions,
            }
            status, data = self._send_http_post(payload, api_key=active_key)
        if status < 200 or status >= 300 or not isinstance(data, dict):
            print(f"[DecisionCurator] fail-open on status={status}: {str(data)[:160]}")
            return None
        return data

    def _evaluate_single_item(self, item: MediaItem) -> dict[str, Any]:
        img_path = item.thumbnail_path or item.file_path
        if not img_path or not img_path.exists():
            return {"scored": False}
        b64_jpeg = self._encode_thumbnail_jpeg(img_path)
        if not b64_jpeg:
            return {"scored": False}
        resp = self._call_decision_api(
            input_items=[{
                "type": "image",
                "data": b64_jpeg,
                "mime_type": "image/jpeg",
            }],
            questions=build_curation_questions(),
        )
        if not resp:
            return {"scored": False}
        return classify_and_score_answers(
            resp.get("answers"),
            memorable_threshold=self.memorable_threshold,
        )

    def curate(
        self,
        items: list[MediaItem],
        features: dict[str, VisionFeatures],
    ) -> tuple[list[MediaItem], list[MediaItem]]:
        """Evaluate candidates with gemini-decision-2 and separate junk from kept assets."""
        if not items:
            return [], []

        if self.concurrency <= 1 or len(items) <= 1:
            outcomes = [self._evaluate_single_item(item) for item in items]
        else:
            with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
                outcomes = list(pool.map(self._evaluate_single_item, items))

        kept: list[MediaItem] = []
        junk: list[MediaItem] = []

        for item, res in zip(items, outcomes):
            feat = features.get(item.media_id)
            if feat is None:
                feat = VisionFeatures(media_id=item.media_id)
                features[item.media_id] = feat

            if not res.get("scored"):
                # Fail-open: retain item untouched when API fails or asset cannot be read
                kept.append(item)
                continue

            cat: PhotoCategory = res["photo_category"]
            feat.photo_category = cat
            feat.memorable_prob = res["memorable_prob"]
            feat.decision_score = res["decision_score"]
            feat.decision_dim_scores = dict(res.get("dim_scores") or {})

            if cat == "junk":
                feat.overall_score = 0.0
                junk.append(item)
            else:
                if res["decision_score"] is not None:
                    video_bonus = 0.05 if item.media_type == "video" else 0.0
                    feat.overall_score = round(
                        min(1.0, (float(res["decision_score"]) / 100.0) + video_bonus),
                        4,
                    )
                kept.append(item)

        return kept, junk

    def recommend_scenic_ratio(
        self,
        kept_items: list[MediaItem],
        features: dict[str, VisionFeatures],
    ) -> Optional[float]:
        """Ask gemini-decision-2 to recommend a scenic/people ratio from pool statistics."""
        if not kept_items:
            return None

        buckets: dict[str, list[float]] = {"people": [], "scenic": [], "food": []}
        for item in kept_items:
            feat = features.get(item.media_id)
            cat = feat.photo_category if feat and feat.photo_category in buckets else (
                "people" if (feat and feat.face_count > 0) else "scenic"
            )
            score = (
                feat.decision_score
                if feat and feat.decision_score is not None
                else (feat.overall_score * 100.0 if feat else 50.0)
            )
            buckets[cat].append(float(score))

        def _fmt_bucket(name: str, scores: list[float]) -> str:
            if not scores:
                return f"- {name}: 0 items (avg_score=0.0, high_quality_>=70=0)"
            avg = sum(scores) / len(scores)
            hq = sum(1 for s in scores if s >= 70.0)
            return f"- {name}: {len(scores)} items (avg_score={avg:.1f}/100, high_quality_>=70={hq})"

        pool_summary = (
            "Travel highlight candidate pool statistics after junk filtering:\n"
            f"- total_qualified_assets: {len(kept_items)}\n"
            + _fmt_bucket("people", buckets["people"]) + "\n"
            + _fmt_bucket("scenic", buckets["scenic"]) + "\n"
            + _fmt_bucket("food", buckets["food"])
        )
        input_items, questions = build_ratio_questions(pool_summary)
        resp = self._call_decision_api(input_items=input_items, questions=questions)
        if not resp or not isinstance(resp.get("answers"), dict):
            return None

        answers = resp["answers"]
        best_key: Optional[str] = None
        best_prob = -1.0
        for key in RATIO_PROFILES:
            raw = answers.get(key, {}).get("noul")
            try:
                prob = float(raw)
                if prob == prob and prob > best_prob:
                    best_prob = prob
                    best_key = key
            except (TypeError, ValueError):
                continue

        return RATIO_PROFILES[best_key] if best_key else None
