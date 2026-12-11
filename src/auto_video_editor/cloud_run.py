from __future__ import annotations

import json
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from .config import PipelineConfig
from .pipeline import run_pipeline
from .stages.firebase_source import (
    FirebaseMediaSource,
    publish_highlight_result,
    resolve_pending_dates,
)


def resolve_cloud_run_dates(
    db: object,
    trip_id: str,
    target_date_env: str = "",
    target_dates_env: str = "",
) -> tuple[str, list[str]]:
    """
    Resolve (primary_target_date, covered_dates) for a Cloud Run Job execution.
    When TARGET_DATES (comma-separated YYYY-MM-DD) is provided, use those explicit dates
    directly; otherwise fall back to TARGET_DATE + any prior deferred dates.
    """
    explicit_dates = sorted({d.strip() for d in target_dates_env.split(",") if d.strip()})
    clean_target = target_date_env.strip()
    if explicit_dates:
        primary_date = clean_target or explicit_dates[-1]
        covered_dates = sorted(set(explicit_dates) | {primary_date})
        return primary_date, covered_dates

    primary_date = clean_target or datetime.now().strftime("%Y-%m-%d")
    covered_dates = resolve_pending_dates(db, trip_id, primary_date)
    return primary_date, covered_dates


def main() -> int:
    """Cloud Run Jobs entrypoint driven by environment variables (zero hardcoded trips)."""
    trip_id = os.environ.get("TRIP_ID", "").strip()
    bucket_name = os.environ.get("GCS_BUCKET", "").strip()
    target_date_env = os.environ.get("TARGET_DATE", "").strip()
    target_dates_env = os.environ.get("TARGET_DATES", "").strip()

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
    )
    source = FirebaseMediaSource(
        trip_id=trip_id,
        target_dates=covered_dates,
        bucket_name=bucket_name,
        firestore_client=db,
        storage_client=storage_client,
    )

    date_label = (
        f"{covered_dates[0]} ~ {covered_dates[-1]}"
        if len(covered_dates) > 1
        else target_date
    )
    title = os.environ.get("HIGHLIGHT_TITLE", "").strip() or f"Daily Highlights — {date_label}"
    subtitle = os.environ.get("HIGHLIGHT_SUBTITLE", "").strip() or trip_id

    scenic_raw = os.environ.get("SCENIC_RATIO", "").strip()
    scenic_ratio = float(scenic_raw) if scenic_raw else None

    with tempfile.TemporaryDirectory(prefix="highlight_job_") as tmp_root:
        tmp_path = Path(tmp_root)
        output_dir = tmp_path / "output"
        quotes_file = tmp_path / "quotes.json"

        # Pre-fetch quotes via source if needed after load_media; write temp quotes if available
        config = PipelineConfig(
            input_dir=tmp_path,
            output_dir=output_dir,
            target_duration_sec=None,  # Auto 30/60/90s or defer (<15)
            pace=os.environ.get("PACE", "balanced"),  # type: ignore[arg-type]
            title=title,
            subtitle=subtitle,
            vision_backend=os.environ.get("VISION_BACKEND", "gcp"),  # type: ignore[arg-type]
            director_backend=os.environ.get("DIRECTOR_BACKEND", "gemini"),  # type: ignore[arg-type]
            gemini_model=os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen"),
            scenic_ratio=scenic_ratio,
            quotes_file=quotes_file,
            workspace_tmp_dir=tmp_path / "work",
        )

        # Wrap source to dump extracted quotes for Stage 2.5 right after Stage 1 loads them
        orig_load = source.load_media

        def _load_and_dump_quotes(run_tmp: Path):
            items = orig_load(run_tmp)
            if source.extracted_quotes:
                quotes_file.write_text(
                    json.dumps([q.model_dump() for q in source.extracted_quotes], ensure_ascii=False),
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
        )
        print(f"[CloudRun] Completed for {trip_id} ({target_date}): {json.dumps(result_doc, ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
