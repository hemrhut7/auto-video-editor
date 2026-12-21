from __future__ import annotations

import json
import math
import re
import time
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional, TypeVar

from pydantic import BaseModel

from ..config import DEFAULT_GEMINI_FALLBACK_CHAIN
from ..models import GeoCluster, MediaItem, QuoteEntry, SpotEntry, VisionFeatures

QUOTE_SCORE_BOOST = 0.25
_T = TypeVar("_T", bound=BaseModel)


_GENERIC_CATEGORY_TERMS = (
    "專賣店",
    "咖啡廳",
    "咖啡店",
    "烘焙甜點",
    "甜點店",
    "拉麵店",
    "居酒屋",
    "餐廳",
    "料理店",
    "燒肉店",
    "壽司店",
    "飲料店",
    "小吃店",
    "飯店餐廳",
    "美食",
)


def is_generic_shop_or_category_label(label: Optional[str]) -> bool:
    """Return True if label looks like a generic food/shop category rather than an area or landmark."""
    text = str(label or "").strip()
    if not text:
        return True
    if any(term in text for term in _GENERIC_CATEGORY_TERMS):
        return True
    return False


_SIMPLIFIED_OR_SHINJITAI_TO_TRAD = str.maketrans(
    {
        # Simplified Chinese & Japanese Shinjitai commonly found in place/landmark names
        "东": "東",
        "关": "關",
        "广": "廣",
        "広": "廣",
        "国": "國",
        "区": "區",
        "县": "縣",
        "県": "縣",
        "岛": "島",
        "屿": "嶼",
        "浜": "濱",
        "滨": "濱",
        "滩": "灘",
        "湾": "灣",
        "駅": "站",
        "沢": "澤",
        "泽": "澤",
        "滝": "瀧",
        "桜": "櫻",
        "樱": "櫻",
        "鉄": "鐵",
        "铁": "鐵",
        "辺": "邊",
        "边": "邊",
        "豊": "豐",
        "丰": "豐",
        "栄": "榮",
        "荣": "榮",
        "黒": "黑",
        "竜": "龍",
        "龙": "龍",
        "蔵": "藏",
        "塩": "鹽",
        "盐": "鹽",
        "観": "觀",
        "观": "觀",
        "楽": "樂",
        "乐": "樂",
        "万": "萬",
        "与": "與",
        "长": "長",
        "门": "門",
        "马": "馬",
        "鸟": "鳥",
        "鹤": "鶴",
        "钏": "釧",
        "带": "帶",
        "别": "別",
        "汤": "湯",
        "温": "溫",
        "宫": "宮",
        "桥": "橋",
        "园": "園",
        "场": "場",
        "楼": "樓",
        "华": "華",
        "兴": "興",
        "达": "達",
        "运": "運",
        "进": "進",
        "连": "連",
        "阳": "陽",
        "阴": "陰",
        "陆": "陸",
        "际": "際",
        "风": "風",
        "飞": "飛",
        "馆": "館",
        "饭": "飯",
        "鲜": "鮮",
        "鱼": "魚",
        "鸣": "鳴",
        "麦": "麥",
        "齐": "齊",
        "亀": "龜",
        "龟": "龜",
        "渋": "澀",
        "浅": "淺",
        "剣": "劍",
        "剑": "劍",
        "浄": "淨",
        "净": "淨",
        "渓": "溪",
        "銭": "錢",
        "钱": "錢",
        "网": "網",
        "狱": "獄",
        "监": "監",
        "庙": "廟",
        "岭": "嶺",
        "峡": "峽",
        "机": "機",
        "车": "車",
        "线": "線",
        "厅": "廳",
        "阁": "閣",
        "钟": "鐘",
        "冈": "岡",
        "岗": "崗",
        "热": "熱",
        "雾": "霧",
        "云": "雲",
        "红": "紅",
        "蓝": "藍",
        "绿": "綠",
        "黄": "黃",
        "银": "銀",
        "铜": "銅",
        "宝": "寶",
        "凤": "鳳",
        "鹰": "鷹",
        "鸽": "鴿",
        "猫": "貓",
        "鲸": "鯨",
        "虾": "蝦",
        "贝": "貝",
        "枫": "楓",
        "叶": "葉",
        "树": "樹",
        "鸡": "雞",
        "鸭": "鴨",
        "猪": "豬",
        "爱": "愛",
        "恋": "戀",
        "梦": "夢",
        "欢": "歡",
        "庆": "慶",
        "寿": "壽",
        "宁": "寧",
        "静": "靜",
        "圣": "聖",
        "药": "藥",
        "师": "師",
        "将": "將",
        "军": "軍",
        "农": "農",
        "学": "學",
        "书": "書",
        "画": "畫",
        "艺": "藝",
        "术": "術",
        "历": "歷",
        "纪": "紀",
        "动": "動",
        "游": "遊",
        "厦": "廈",
        "庄": "莊",
        "轩": "軒",
        "乡": "鄉",
        "镇": "鎮",
        "处": "處",
        "点": "點",
        "内": "內",
        "旧": "舊",
        "宽": "寬",
        "远": "遠",
        "坏": "壞",
        "丑": "醜",
        "岁": "歲",
        "节": "節",
        "会": "會",
        "览": "覽",
        "剧": "劇",
        "体": "體",
        "图": "圖",
        "宾": "賓",
        "货": "貨",
        "码": "碼",
        "头": "頭",
        "缆": "纜",
        "灯": "燈",
        "遗": "遺",
        "迹": "跡",
        "胜": "勝",
        "护": "護",
        "产": "產",
        "开": "開",
        "拓": "拓",
        "萨": "薩",
        "幌": "幌",
    }
)
_CJK_IDEOGRAPH_RE = re.compile(r"[\u4e00-\u9fff]")
_JAPANESE_KANA_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff]")


def normalize_to_traditional_chinese_chars(text: Optional[str]) -> str:
    """Deterministically normalize common Simplified Chinese & Japanese Shinjitai chars to Traditional Chinese."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return ""
    return cleaned.translate(_SIMPLIFIED_OR_SHINJITAI_TO_TRAD)


def needs_traditional_chinese_translation(label: Optional[str]) -> bool:
    """Return True if a landmark/place label contains Japanese kana or lacks CJK characters (e.g., English)."""
    text = normalize_to_traditional_chinese_chars(label)
    if not text:
        return False
    if _JAPANESE_KANA_RE.search(text):
        return True
    if not _CJK_IDEOGRAPH_RE.search(text):
        return True
    return False


def translate_labels_to_traditional_chinese(
    labels: list[str],
    api_key: Optional[str],
    *,
    model_chain: Optional[list[str]] = None,
) -> dict[str, str]:
    """Batch-translate non-Traditional-Chinese landmark/area labels into Taiwan Traditional Chinese via Gemini."""
    pending: list[str] = []
    seen: set[str] = set()
    for raw in labels:
        norm = normalize_to_traditional_chinese_chars(raw)
        if not norm or norm in seen or not needs_traditional_chinese_translation(norm):
            continue
        seen.add(norm)
        pending.append(norm)

    if not pending or not api_key:
        return {}

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    models = list(dict.fromkeys((model_chain or []) + DEFAULT_GEMINI_FALLBACK_CHAIN))
    prompt = (
        "請將以下旅遊地標或地區名稱全部翻譯並轉換為台灣慣用的繁體中文地名。\n"
        "嚴格要求：\n"
        "1. 每個結果必須是自然、正確的純繁體中文（嚴禁英文、日文平假名／片假名或簡體中文）。\n"
        "2. 保留簡潔易讀的地名或著名地標名（例如 Sapporo -> 札幌、Otaru Canal -> 小樽運河、Hakodate -> 函館、Ritsurin Garden -> 栗林公園）。\n"
        "3. 請回傳純 JSON 物件，key 為原始輸入字串，value 為對應的繁體中文地名。\n\n"
        f"待翻譯清單 (JSON)：\n{json.dumps(pending, ensure_ascii=False, indent=2)}"
    )

    for candidate_model in models:
        try:
            resp = client.models.generate_content(
                model=candidate_model,
                contents=[prompt],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.0,
                ),
            )
            parsed = json.loads(resp.text or "{}")
            if not isinstance(parsed, dict):
                continue
            out: dict[str, str] = {}
            for src in pending:
                val = parsed.get(src)
                if not isinstance(val, str):
                    continue
                trad = normalize_to_traditional_chinese_chars(val)
                if trad and not needs_traditional_chinese_translation(trad):
                    out[src] = trad
            return out
        except Exception as exc:
            print(f"[GeoContext] Traditional Chinese label translation failed on {candidate_model}: {exc}")
            continue
    return {}


def enforce_traditional_chinese_labels(
    *,
    items: Optional[list[MediaItem]] = None,
    clusters: Optional[list[GeoCluster]] = None,
    features: Optional[dict[str, VisionFeatures]] = None,
    edl: Optional[Any] = None,
    outro_route_points: Optional[list[dict[str, Any]]] = None,
    api_key: Optional[str] = None,
    model_chain: Optional[list[str]] = None,
    translator_fn: Optional[Callable[[list[str]], dict[str, str]]] = None,
) -> dict[str, str]:
    """
    Normalize all landmark/area labels across items, geo clusters, Vision features, EDL clips,
    map transitions, and outro route points into Traditional Chinese.
    Performs deterministic char normalization first, then one batch translation for any remaining
    English or Japanese-kana labels.
    """
    to_translate: list[str] = []

    def _collect_and_normalize(raw: Optional[str]) -> Optional[str]:
        if raw is None:
            return None
        norm = normalize_to_traditional_chinese_chars(raw)
        if not norm:
            return norm
        if needs_traditional_chinese_translation(norm):
            to_translate.append(norm)
        return norm

    for item in items or []:
        if item.spot_name:
            item.spot_name = _collect_and_normalize(item.spot_name)

    for cl in clusters or []:
        if cl.place_name:
            cl.place_name = _collect_and_normalize(cl.place_name)

    for feat in (features or {}).values():
        if feat.landmarks:
            feat.landmarks = [
                norm
                for lm in feat.landmarks
                if (norm := _collect_and_normalize(lm))
            ]

    if edl is not None:
        for clip in getattr(edl, "clips", []) or []:
            if clip.landmark_label:
                clip.landmark_label = _collect_and_normalize(clip.landmark_label)
        for tr in getattr(edl, "map_transitions", []) or []:
            if tr.from_label:
                tr.from_label = _collect_and_normalize(tr.from_label) or ""
            if tr.to_label:
                tr.to_label = _collect_and_normalize(tr.to_label) or ""

    for pt in outro_route_points or []:
        if isinstance(pt, dict) and pt.get("name"):
            pt["name"] = _collect_and_normalize(str(pt["name"])) or ""

    unique_pending = list(dict.fromkeys(to_translate))
    mapping: dict[str, str] = {}
    if unique_pending:
        raw_map = (
            translator_fn(unique_pending)
            if translator_fn is not None
            else translate_labels_to_traditional_chinese(
                unique_pending,
                api_key=api_key,
                model_chain=model_chain,
            )
        )
        for k, v in (raw_map or {}).items():
            trad = normalize_to_traditional_chinese_chars(v)
            if trad and not needs_traditional_chinese_translation(trad):
                mapping[normalize_to_traditional_chinese_chars(k)] = trad

    if not mapping:
        return mapping

    def _apply(val: Optional[str]) -> Optional[str]:
        if not val:
            return val
        return mapping.get(val, val)

    for item in items or []:
        if item.spot_name:
            item.spot_name = _apply(item.spot_name)

    for cl in clusters or []:
        if cl.place_name:
            cl.place_name = _apply(cl.place_name)

    for feat in (features or {}).values():
        if feat.landmarks:
            feat.landmarks = [mapping.get(lm, lm) for lm in feat.landmarks]

    if edl is not None:
        for clip in getattr(edl, "clips", []) or []:
            if clip.landmark_label:
                clip.landmark_label = _apply(clip.landmark_label)
        for tr in getattr(edl, "map_transitions", []) or []:
            if tr.from_label:
                tr.from_label = mapping.get(tr.from_label, tr.from_label)
            if tr.to_label:
                tr.to_label = mapping.get(tr.to_label, tr.to_label)

    for pt in outro_route_points or []:
        if isinstance(pt, dict) and pt.get("name"):
            pt["name"] = mapping.get(pt["name"], pt["name"])[:16]

    return mapping


def sanitize_location_label(label: Optional[str]) -> Optional[str]:
    """Normalize a place/landmark label to Traditional Chinese and drop time-slot, generic travel, or shop-category labels."""
    text = normalize_to_traditional_chinese_chars(label)
    if not text or text.endswith("時段") or text == "旅途移動":
        return None
    if is_generic_shop_or_category_label(text):
        return None
    return text


def haversine_meters(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Compute great-circle distance in meters between two WGS84 coordinates."""
    r = 6371000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lng2 - lng1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def _load_json_entries(path: Optional[Path], container_key: str, model_cls: type[_T]) -> list[_T]:
    if not path or not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    entries = raw.get(container_key, []) if isinstance(raw, dict) else raw
    out: list[_T] = []
    for entry in entries:
        try:
            out.append(model_cls(**entry))
        except Exception:
            continue
    return out


def load_spots_file(path: Optional[Path]) -> list[SpotEntry]:
    """Load spot entries from a JSON file (list or {'spots': [...]})"""
    return _load_json_entries(path, "spots", SpotEntry)


def load_quotes_file(path: Optional[Path]) -> list[QuoteEntry]:
    """Load message board quotes from a JSON file (list or {'quotes': [...]})"""
    return _load_json_entries(path, "quotes", QuoteEntry)


def apply_quote_score_boost(
    items: list[MediaItem],
    features: dict[str, VisionFeatures],
) -> None:
    """Apply consistent QUOTE_SCORE_BOOST to items that have an attached quote."""
    for item in items:
        if item.quote_text and item.media_id in features:
            features[item.media_id].overall_score = round(
                features[item.media_id].overall_score + QUOTE_SCORE_BOOST, 4
            )


def match_nearest_spot(
    lat: float,
    lng: float,
    spots: list[SpotEntry],
    radius_m: float = 400.0,
) -> Optional[str]:
    """Find the closest trip spot within radius_m."""
    best_name: Optional[str] = None
    best_dist = radius_m
    for spot in spots:
        dist = haversine_meters(lat, lng, spot.lat, spot.lng)
        if dist <= best_dist:
            best_dist = dist
            best_name = spot.name
    return best_name


def _reverse_geocode_nominatim(
    lat: float,
    lng: float,
    cache: dict[str, str],
) -> tuple[Optional[str], bool]:
    """Low-frequency area-level reverse geocode via OSM Nominatim (city/district only, never single shops)."""
    cache_key = f"area:{lat:.2f},{lng:.2f}"
    if cache_key in cache:
        return (cache[cache_key] or None), False

    query = urllib.parse.urlencode(
        {"format": "jsonv2", "lat": f"{lat:.6f}", "lon": f"{lng:.6f}", "zoom": "12", "accept-language": "zh-Hant,zh-TW,zh-HK,zh,en"}
    )
    url = f"https://nominatim.openstreetmap.org/reverse?{query}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "auto-video-editor/0.3 (travel highlight area resolver)"},
    )
    name: Optional[str] = None
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        addr = payload.get("address", {}) if isinstance(payload, dict) else {}
        # Strictly area/city level — never use payload["name"] / amenity / shop
        raw_name = (
            addr.get("city")
            or addr.get("town")
            or addr.get("village")
            or addr.get("municipality")
            or addr.get("suburb")
            or addr.get("city_district")
            or addr.get("county")
            or addr.get("state")
        )
        if raw_name:
            name = normalize_to_traditional_chinese_chars(str(raw_name))
    except Exception:
        pass
    finally:
        # Always obey Nominatim's 1 req/sec rate limit and negative-cache misses
        cache[cache_key] = name or ""
        time.sleep(1.0)
    return name, True


def cluster_media_by_location(
    items: list[MediaItem],
    features: dict[str, VisionFeatures],
    spots: Optional[list[SpotEntry]] = None,
    radius_m: float = 400.0,
    enable_geocode: bool = False,
    cache_path: Optional[Path] = None,
    area_radius_m: float = 2500.0,
) -> list[GeoCluster]:
    """
    Group media with GPS coordinates into broad area chapters (default 2.5 km) and resolve
    safe area or major itinerary spot names ONLY via:
      (1) tight spots.json match (<= min(radius_m, 250m)) for major trip landmarks
      (2) area-level reverse geocoding (city/district, never individual shop POIs)
    Never broadcasts unverified shop names or Vision landmarks across a cluster.
    """
    spots_list = spots or []
    spot_match_radius = min(float(radius_m), 250.0) if radius_m > 0 else 250.0
    cluster_radius = max(float(area_radius_m), float(radius_m))
    clusters: list[GeoCluster] = []
    matched_spot_by_item: dict[str, str] = {}

    for item in items:
        item.spot_name = sanitize_location_label(item.spot_name)
        if item.lat is None or item.lng is None:
            continue

        matched_spot = sanitize_location_label(
            match_nearest_spot(item.lat, item.lng, spots_list, radius_m=spot_match_radius)
        )
        if matched_spot:
            item.spot_name = matched_spot
            matched_spot_by_item[item.media_id] = matched_spot
            feat = features.get(item.media_id)
            if feat and matched_spot not in feat.landmarks:
                feat.landmarks.insert(0, matched_spot)

        target_cluster: Optional[GeoCluster] = None
        for cl in clusters:
            if haversine_meters(item.lat, item.lng, cl.center_lat, cl.center_lng) <= cluster_radius:
                target_cluster = cl
                break

        if target_cluster is None:
            cid = f"stop_{len(clusters) + 1:02d}"
            target_cluster = GeoCluster(
                cluster_id=cid,
                center_lat=item.lat,
                center_lng=item.lng,
                place_name=matched_spot,
                media_ids=[item.media_id],
            )
            clusters.append(target_cluster)
        else:
            n = len(target_cluster.media_ids)
            target_cluster.center_lat = round((target_cluster.center_lat * n + item.lat) / (n + 1), 6)
            target_cluster.center_lng = round((target_cluster.center_lng * n + item.lng) / (n + 1), 6)
            target_cluster.media_ids.append(item.media_id)

        item.cluster_id = target_cluster.cluster_id

    # Resolve each area cluster's place_name via (1) majority spots.json match, (2) area-level Nominatim, (3) clean pre-set area name
    item_map = {m.media_id: m for m in items}
    geo_cache: dict[str, str] = {}
    cache_dirty = False
    if enable_geocode and cache_path and cache_path.exists():
        try:
            geo_cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            geo_cache = {}

    for cl in clusters:
        # 1. Most frequent verified spots.json match in this area cluster
        spot_counts: dict[str, int] = {}
        for mid in cl.media_ids:
            ms = matched_spot_by_item.get(mid)
            if ms:
                spot_counts[ms] = spot_counts.get(ms, 0) + 1
        if spot_counts:
            cl.place_name = max(spot_counts.items(), key=lambda kv: kv[1])[0]

        # 2. Area-level Nominatim reverse geocode (city/town/suburb only)
        if not cl.place_name and enable_geocode:
            resolved, dirty = _reverse_geocode_nominatim(cl.center_lat, cl.center_lng, geo_cache)
            cl.place_name = sanitize_location_label(resolved)
            cache_dirty = cache_dirty or dirty

        # 3. Fallback to sanitized explicit spot_name on member items (never Vision shop landmarks)
        if not cl.place_name:
            for mid in cl.media_ids:
                m = item_map.get(mid)
                if m and m.spot_name:
                    cl.place_name = m.spot_name
                    break

    # Merge distinct clusters that resolved to the exact same area/city name so same-area photos stay unified
    merged_clusters: list[GeoCluster] = []
    by_place_name: dict[str, GeoCluster] = {}
    for cl in clusters:
        key = cl.place_name.strip() if cl.place_name else ""
        if key and key in by_place_name:
            host = by_place_name[key]
            n_host = len(host.media_ids)
            n_new = len(cl.media_ids)
            if n_host + n_new > 0:
                host.center_lat = round((host.center_lat * n_host + cl.center_lat * n_new) / (n_host + n_new), 6)
                host.center_lng = round((host.center_lng * n_host + cl.center_lng * n_new) / (n_host + n_new), 6)
            host.media_ids.extend(cl.media_ids)
            for mid in cl.media_ids:
                m = item_map.get(mid)
                if m:
                    m.cluster_id = host.cluster_id
        else:
            if key:
                by_place_name[key] = cl
            merged_clusters.append(cl)

    # Propagate safe area/major-spot label only to items without an explicit verified spot match
    for cl in merged_clusters:
        if cl.place_name:
            for mid in cl.media_ids:
                m = item_map.get(mid)
                if m and mid not in matched_spot_by_item:
                    m.spot_name = cl.place_name

    if cache_dirty and cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(geo_cache, ensure_ascii=False, indent=2), encoding="utf-8")

    return merged_clusters


def _quote_timestamp_sec(quote: QuoteEntry) -> Optional[float]:
    if quote.createdAtMs is not None:
        return quote.createdAtMs / 1000.0
    if quote.date:
        try:
            return datetime.fromisoformat(quote.date).timestamp()
        except Exception:
            pass
    return None


def _extract_quote_filenames(quote: QuoteEntry) -> set[str]:
    names = {Path(f).name.lower() for f in quote.media_files if f}
    for m in quote.media:
        if not isinstance(m, dict):
            continue
        for key in ("fileName", "filename", "name", "storagePath", "url"):
            val = m.get(key)
            if isinstance(val, str) and val:
                names.add(Path(val.split("?")[0]).name.lower())
    return names


def attach_quotes_to_media(
    items: list[MediaItem],
    features: dict[str, VisionFeatures],
    quotes: list[QuoteEntry],
    geo_radius_m: float = 300.0,
    time_window_sec: float = 1800.0,
) -> int:
    """
    Attach message board quotes to media items by exact filename or spatio-temporal proximity.
    Enforces anonymity when isAnonymous=True and boosts VisionFeatures.overall_score.
    """
    if not items or not quotes:
        return 0

    matched_count = 0
    by_filename: dict[str, list[MediaItem]] = {}
    by_stem: dict[str, list[MediaItem]] = {}
    for m in items:
        by_filename.setdefault(m.file_path.name.lower(), []).append(m)
        by_stem.setdefault(m.file_path.stem.lower(), []).append(m)

    for q in quotes:
        text = q.text.strip()
        if not text:
            continue

        targets: list[MediaItem] = []
        for fname in _extract_quote_filenames(q):
            matches = by_filename.get(fname) or by_stem.get(Path(fname).stem.lower()) or []
            for m in matches:
                if m not in targets:
                    targets.append(m)

        if not targets and q.lat is not None and q.lng is not None:
            q_ts = _quote_timestamp_sec(q)
            best_item: Optional[MediaItem] = None
            best_score = float("inf")
            for m in items:
                if m.lat is None or m.lng is None:
                    continue
                dist = haversine_meters(q.lat, q.lng, m.lat, m.lng)
                if dist > geo_radius_m:
                    continue
                if q_ts is not None and m.captured_at is not None:
                    dt = abs(q_ts - m.captured_at.timestamp())
                    if dt > time_window_sec:
                        continue
                    score = dist + dt * 0.2
                else:
                    score = dist
                if score < best_score:
                    best_score = score
                    best_item = m
            if best_item is not None:
                targets.append(best_item)

        for target in targets:
            if target.quote_text:
                continue
            target.quote_text = text
            target.is_anonymous_quote = bool(q.isAnonymous)
            # Strict privacy rule: never expose speaker name if anonymous
            target.quote_speaker = None if q.isAnonymous else (q.speaker.strip() or None)
            if not q.isAnonymous and target.quote_speaker and target.uploader == "Traveler":
                target.uploader = target.quote_speaker

            feat = features.get(target.media_id)
            if feat:
                feat.overall_score = round(feat.overall_score + QUOTE_SCORE_BOOST, 4)
            matched_count += 1

    return matched_count


def _naive_local_ts(dt: datetime) -> float:
    """Convert datetime to comparable seconds (stripping tzinfo so naive local EXIF timestamps compare consistently)."""
    if dt.tzinfo is not None:
        return dt.replace(tzinfo=None).timestamp()
    return dt.timestamp()


def infer_locations_by_capture_time(
    items: list[MediaItem],
    *,
    max_time_diff_sec: float = 1800.0,
    max_conflict_dist_m: float = 1000.0,
) -> int:
    """
    Infer coordinates (and optional spot_name) for EXIF-timestamped media missing GPS
    (e.g. Android Photo Picker stripped GPS or stale hotel device GPS was rejected)
    by matching nearby anchored media captured within max_time_diff_sec on the same day.
    Refuses to guess if conflicting distant anchors (> max_conflict_dist_m) exist nearby.
    """
    if not items or max_time_diff_sec <= 0:
        return 0

    anchors: list[MediaItem] = [
        m
        for m in items
        if m.lat is not None
        and m.lng is not None
        and m.captured_at is not None
        and (m.has_exif_captured_at or m.coord_source in ("exif", "gps", "device"))
    ]
    if not anchors:
        return 0

    inferred_count = 0
    for item in items:
        if item.lat is not None and item.lng is not None:
            continue
        if not item.has_exif_captured_at or item.captured_at is None:
            continue

        item_ts = _naive_local_ts(item.captured_at)
        item_date = item.captured_at.date()
        nearby: list[tuple[float, MediaItem]] = []
        for anchor in anchors:
            if anchor.media_id == item.media_id or anchor.captured_at is None:
                continue
            if anchor.captured_at.date() != item_date:
                continue
            dt_sec = abs(_naive_local_ts(anchor.captured_at) - item_ts)
            if dt_sec <= max_time_diff_sec:
                nearby.append((dt_sec, anchor))

        if not nearby:
            continue

        same_uploader = [
            pair
            for pair in nearby
            if item.uploader
            and item.uploader != "Traveler"
            and pair[1].uploader == item.uploader
        ]
        pool = same_uploader if same_uploader else nearby
        best_dt, best_anchor = min(pool, key=lambda pair: pair[0])

        # Safety guard: abort if another anchor at a similarly close time is > max_conflict_dist_m away
        conflict_window = max(600.0, best_dt * 1.5)
        has_conflict = False
        for other_dt, other_anchor in pool:
            if other_anchor.media_id == best_anchor.media_id:
                continue
            if other_dt > conflict_window:
                continue
            assert best_anchor.lat is not None and best_anchor.lng is not None
            assert other_anchor.lat is not None and other_anchor.lng is not None
            if haversine_meters(best_anchor.lat, best_anchor.lng, other_anchor.lat, other_anchor.lng) > max_conflict_dist_m:
                has_conflict = True
                break
        if has_conflict:
            continue

        item.lat = best_anchor.lat
        item.lng = best_anchor.lng
        item.coord_source = "time_inferred"
        if not item.spot_name and best_anchor.spot_name:
            item.spot_name = best_anchor.spot_name
        inferred_count += 1

    return inferred_count
