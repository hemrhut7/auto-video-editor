from __future__ import annotations

import json
import os
import sys
import tempfile
from datetime import date, datetime
from pathlib import Path

from .config import PipelineConfig
from .pipeline import run_pipeline
from .stages.director import format_date_range_label
from .stages.firebase_source import (
    TRIP_RECAP_DOC_ID,
    FirebaseMediaSource,
    extract_route_points_for_dates,
    load_highlight_state,
    load_trip_visual_config,
    publish_highlight_result,
    resolve_pending_dates,
)


def _is_iso_date(val: str) -> bool:
    try:
        date.fromisoformat(str(val).strip())
        return True
    except ValueError:
        return False


def resolve_cloud_run_dates(
    db: object,
    trip_id: str,
    target_date_env: str = "",
    target_dates_env: str = "",
    highlight_mode: str = "daily",
) -> tuple[str, list[str]]:
    """
    Resolve (primary_target_date, covered_dates) for a Cloud Run Job execution.
    When TARGET_DATES (comma-separated YYYY-MM-DD) is provided, use those explicit dates
    directly; otherwise fall back to TARGET_DATE + any prior deferred dates.
    For trip_recap (non-YYYY-MM-DD primary_date), never inject 'trip_recap' into covered_dates.
    """
    explicit_dates = sorted({d.strip() for d in target_dates_env.split(",") if d.strip()})
    clean_target = target_date_env.strip()
    is_recap = str(highlight_mode or "daily").strip().lower() == "trip_recap" or clean_target == TRIP_RECAP_DOC_ID
    if explicit_dates:
        primary_date = clean_target or (TRIP_RECAP_DOC_ID if is_recap else explicit_dates[-1])
        if is_recap or not _is_iso_date(primary_date):
            covered_dates = explicit_dates
        else:
            covered_dates = sorted(set(explicit_dates) | {primary_date})
        return primary_date, covered_dates

    primary_date = clean_target or (TRIP_RECAP_DOC_ID if is_recap else datetime.now().strftime("%Y-%m-%d"))
    if is_recap:
        return primary_date, []
    covered_dates = resolve_pending_dates(db, trip_id, primary_date)
    return primary_date, covered_dates


def main() -> int:
    """Cloud Run Jobs entrypoint driven by environment variables (zero hardcoded trips)."""
    trip_id = os.environ.get("TRIP_ID", "").strip()
    bucket_name = os.environ.get("GCS_BUCKET", "").strip()
    target_date_env = os.environ.get("TARGET_DATE", "").strip()
    target_dates_env = os.environ.get("TARGET_DATES", "").strip()
    highlight_mode = os.environ.get("HIGHLIGHT_MODE", "daily").strip().lower()
    if target_date_env == TRIP_RECAP_DOC_ID:
        highlight_mode = "trip_recap"
    is_recap = highlight_mode == "trip_recap"

    if not trip_id or not bucket_name:
        print("[ERROR] TRIP_ID and GCS_BUCKET environment variables are required.", file=sys.stderr)
        return 1

    from google.cloud import firestore, storage

    db = firestore.Client()
    storage_client = storage.Client()

    target_date, covered_dates = resolve_cloud_run_dates(
        db=db,
        trip_id=trip_id,
        target_date_env=target_date_env,
        target_dates_env=target_dates_env,
        highlight_mode=highlight_mode,
    )
    force_reinclude = is_recap or os.environ.get("FORCE_REINCLUDE", "").strip().lower() in ("1", "true", "yes")
    use_incremental = (not target_dates_env.strip()) and (not force_reinclude) and (not is_recap)
    exclude_consumed = not force_reinclude
    highlight_state = load_highlight_state(db, trip_id, exclude_date_key=target_date)

    parsed_dates: list[date] = []
    for ds in covered_dates:
        try:
            parsed_dates.append(date.fromisoformat(str(ds).strip()))
        except ValueError:
            continue
    date_label = format_date_range_label(parsed_dates) or target_date
    title = os.environ.get("HIGHLIGHT_TITLE", "").strip() or date_label
    subtitle = os.environ.get("HIGHLIGHT_SUBTITLE", "").strip() or date_label

    scenic_raw = os.environ.get("SCENIC_RATIO", "").strip()
    scenic_ratio = float(scenic_raw) if scenic_raw else None
    enable_decision_raw = os.environ.get("ENABLE_DECISION_CURATION", "true").strip().lower()
    enable_decision_curation = enable_decision_raw not in ("0", "false", "no", "off")

    with tempfile.TemporaryDirectory(prefix="highlight_job_") as tmp_root:
        tmp_path = Path(tmp_root)
        output_dir = tmp_path / "output"
        quotes_file = tmp_path / "quotes.json"
        menus_file = tmp_path / "menus.json"
        visual_cfg = load_trip_visual_config(
            db=db,
            storage_client=storage_client,
            bucket_name=bucket_name,
            trip_id=trip_id,
            temp_dir=tmp_path,
        )
        source = FirebaseMediaSource(
            trip_id=trip_id,
            target_dates=covered_dates,
            bucket_name=bucket_name,
            firestore_client=db,
            storage_client=storage_client,
            incremental=use_incremental,
            upper_bound_date=target_date,
            consumed_storage_paths=set(highlight_state["consumedStoragePaths"]),
            consumed_quote_ids=set(highlight_state["consumedQuoteIds"]),
            consumed_menu_ids=set(highlight_state["consumedMenuIds"]),
            exclude_consumed=exclude_consumed,
            tz_offset_hours=float(visual_cfg.get("tz_offset_hours", 9.0)),
            highlight_mode=highlight_mode,
        )

        outro_route_points = extract_route_points_for_dates(
            visual_cfg.get("daily_itinerary"),
            covered_dates,
        )
        # Pre-fetch quotes & menus via source right after Stage 1 loads them
        config = PipelineConfig(
            input_dir=tmp_path,
            output_dir=output_dir,
            target_duration_sec=None,  # Auto 30/60/90s or defer (<15); trip_recap uses 60-90s & min 3 assets
            min_assets_30s=3 if is_recap else 15,
            min_dynamic_duration_sec=60.0 if is_recap else 25.0,
            max_dynamic_duration_sec=90.0 if is_recap else 95.0,
            pace=os.environ.get("PACE", "energetic"),  # type: ignore[arg-type]
            title=title,
            subtitle=subtitle,
            vision_backend=os.environ.get("VISION_BACKEND", "gcp"),  # type: ignore[arg-type]
            director_backend=os.environ.get("DIRECTOR_BACKEND", "gemini"),  # type: ignore[arg-type]
            gemini_model=os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen"),
            enable_decision_curation=enable_decision_curation,
            scenic_ratio=scenic_ratio,
            quotes_file=quotes_file,
            menus_file=menus_file,
            trip_story_summary=highlight_state["tripStorySummary"],
            highlight_mode="trip_recap" if is_recap else "daily",
            balance_per_day=is_recap,
            past_titles=highlight_state["pastTitles"],
            outro_style=("journey_map_recap" if is_recap else os.environ.get("OUTRO_STYLE", "").strip()),
            outro_duration_sec=6.5 if is_recap else 4.8,
            used_outro_styles=[] if is_recap else list(highlight_state.get("usedOutroStyles") or []),
            outro_route_points=outro_route_points,
            theme_primary_color=visual_cfg["theme_primary_color"],
            theme_bg_color=visual_cfg["theme_bg_color"],
            handdrawn_map_path=visual_cfg["handdrawn_map_path"],
            handdrawn_map_bounds=visual_cfg["handdrawn_map_bounds"],
            enable_geocode=True,
            workspace_tmp_dir=tmp_path / "work",
        )

        # Wrap source to dump extracted quotes & menus for Stage 2.5 / Stage 3 right after Stage 1 loads them
        orig_load = source.load_media

        def _load_and_dump_quotes(run_tmp: Path):
            items = orig_load(run_tmp)
            if source.extracted_quotes:
                quotes_file.write_text(
                    json.dumps([q.model_dump() for q in source.extracted_quotes], ensure_ascii=False),
                    encoding="utf-8",
                )
            if source.extracted_menus:
                menus_file.write_text(
                    json.dumps([m.model_dump() for m in source.extracted_menus], ensure_ascii=False),
                    encoding="utf-8",
                )
            return items

        source.load_media = _load_and_dump_quotes  # type: ignore[method-assign]
        report = run_pipeline(config, media_source=source)

        result_doc = publish_highlight_result(
            db=db,
            storage_client=storage_client,
            bucket_name=bucket_name,
            trip_id=trip_id,
            target_date=target_date,
            covered_dates=covered_dates,
            report=report,
            title=title,
            subtitle=subtitle,
            kind="trip_recap" if is_recap else "daily",
            scanned_storage_paths=source.scanned_storage_paths,
            scanned_quote_ids=source.scanned_quote_ids,
            scanned_menu_ids=source.scanned_menu_ids,
        )
        print(f"[CloudRun] Completed for {trip_id} ({target_date}): {json.dumps(result_doc, ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
