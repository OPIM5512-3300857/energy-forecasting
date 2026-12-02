# forecast-24h: YOUR model forecasts Connecticut electricity load for the next 24 hours, every hour.
#
# Every hour (:20, after the weather scrapers at :05 and the ISO-NE scraper at :15) this function:
#   1. loads your live model:          gs://<bucket>/energy/models/model.joblib (+ model_card.json)
#   2. picks the next 24 FULL hours:   if it runs at 2:20 p.m., it forecasts 3 p.m. today ... 2 p.m. tomorrow
#   3. builds the features with make_features(), the SAME code as the Lab 5 notebook:
#        weather  -> the newest NWS forecast for each hour (bdl_weather_forecast_master.csv)
#        load     -> the load at the same hour yesterday (ct_load_5min_hourly_master.csv, live five-minute load)
#   4. adds a low and high value (an 80% range: 10th and 90th percentiles) if your model card says how (Lab 6):
#        "range_method": "quantile_models"  -> two more models, energy/models/model_low.joblib and model_high.joblib
#        "range_method": "offsets_by_hour"  -> "range_offsets_mw": {"low": [24 MW], "high": [24 MW]}, by Connecticut hour
#        "range_method": "range_model"      -> Final project: ONE model, energy/models/model_qrf.joblib, fed the NWS
#                                              forecast only. model.predict(X) returns 3 columns: low, expected, high
#                                              (e.g. a pipeline ending in a quantile forest with default_quantiles=
#                                              [0.1, 0.5, 0.9]). A plain quantile forest also works: it is asked for its
#                                              10th, 50th and 90th percentiles. "quantile_forest" = same thing (older name)
#        "range_method": "hrrr_qrf_pooled"  -> Lab 6C: energy/models/model_qrf.joblib (a quantile forest) on EVERY recent HRRR
#                                              run that covers each hour (weather uncertainty), pooled into one low,
#                                              expected and high. HRRR runs come from Dr. Dave's class file (HRRR_RUNS_URL);
#                                              if it is missing or stale, the NWS forecast is used instead
#        no "range_method" (Lab 5)          -> expected value only (the low and high columns stay empty)
#   5. writes 24 rows (target_hour_utc, predicted_low_mw, predicted_load_mw, predicted_high_mw, ...):
#        gs://<bucket>/energy/forecasts/latest.csv                       <- replaced every hour (Lab 6 reads this one)
#        gs://<bucket>/energy/forecasts/history/<issued time>.csv        <- one file per hour, never overwritten
#        gs://<bucket>/energy/datasets/forecasts_master.csv              <- every forecast you ever made, in one table
# No model yet? It politely does nothing ("status": "no_model"). No ISO-NE data yet? "status": "no_load_data".
# HTTP entrypoint: forecast_24h_http

import hashlib
import io
import json
import logging
import os
import re
import tempfile
import threading
import traceback
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from google.cloud import storage
from pandas.tseries.holiday import USFederalHolidayCalendar

from final_features import add_range_features
from precision_forecast import predict_24h

PROJECT_ID = os.getenv("PROJECT_ID", "")
GCS_BUCKET = os.getenv("GCS_BUCKET", "")
ENERGY_PREFIX = os.getenv("ENERGY_PREFIX", "energy")
HOURS_AHEAD = int(os.getenv("HOURS_AHEAD", "24"))

MODEL_KEY = f"{ENERGY_PREFIX}/models/model.joblib"
CARD_KEY = f"{ENERGY_PREFIX}/models/model_card.json"
LOW_MODEL_KEY = f"{ENERGY_PREFIX}/models/model_low.joblib"
HIGH_MODEL_KEY = f"{ENERGY_PREFIX}/models/model_high.joblib"
QRF_MODEL_KEY = f"{ENERGY_PREFIX}/models/model_qrf.joblib"
# Lab 6C: the class HRRR file, rewritten every hour at :05 by Dr. Dave's hrrr-bdl job (8 newest runs, 0-48 hours ahead)
HRRR_RUNS_URL = os.getenv("HRRR_RUNS_URL", "https://storage.googleapis.com/opim5512-leaderboard-f26/weather/bdl_hrrr_runs.csv")
HRRR_MAX_AGE_HOURS = 14        # newest run older than this = something is wrong upstream: use the NWS forecast instead
# 20 percentiles, each the middle of a 5% slice of the chances (2.5%, 7.5%, ..., 97.5%), same as the Lab 6C notebook
POOL_QUANTILES = [0.025, 0.075, 0.125, 0.175, 0.225, 0.275, 0.325, 0.375, 0.425, 0.475, 0.525, 0.575, 0.625, 0.675, 0.725,
                  0.775, 0.825, 0.875, 0.925, 0.975]
WEATHER_KEY = f"{ENERGY_PREFIX}/datasets/bdl_weather_forecast_master.csv"
LOAD_KEY = f"{ENERGY_PREFIX}/datasets/ct_load_5min_hourly_master.csv"
LATEST_KEY = f"{ENERGY_PREFIX}/forecasts/latest.csv"
HISTORY_PREFIX = f"{ENERGY_PREFIX}/forecasts/history"
MASTER_KEY = f"{ENERGY_PREFIX}/datasets/forecasts_master.csv"
RAW_LEAD1_PREFIX = f"{ENERGY_PREFIX}/forecasts/lead1_raw"
IMPLEMENTATION = "precision_horizon_v1"
CORRECTION_MODE = "lead1_recent_residual_v1"
PRECISION_HISTORY = f"{ENERGY_PREFIX}/models/history"
PRECISION_SHA = re.compile(r"[0-9a-f]{64}")
_bundle_lock = threading.Lock()
_bundle_cache = None

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(message)s")

# ----------------------------------------------------------------------------------------------------------------
# make_features: copied word for word from the Lab 5 notebook (Part 3). Change it there, change it here.
# ----------------------------------------------------------------------------------------------------------------
WEATHER = ["temp_f", "dewpoint_f", "rel_humidity_pct", "wind_speed_mph", "cloud_cover_pct"]
CALENDAR = ["hour", "day_of_week", "month", "is_weekend", "is_holiday"]
FEATURES = CALENDAR + WEATHER + ["load_yesterday_mw"]


def make_features(hours_utc, weather, load):
    """One row of model inputs per hour.
    hours_utc: the hours to describe (UTC).  weather: table indexed by UTC hour with the WEATHER columns.
    load: Connecticut load in MW, indexed by UTC hour (only hours that are already over)."""
    hours_utc = pd.DatetimeIndex(hours_utc)
    local = hours_utc.tz_convert("America/New_York")           # people use electricity on local time
    out = pd.DataFrame(index=hours_utc)
    out["hour"] = local.hour
    out["day_of_week"] = local.dayofweek                       # 0 = Monday ... 6 = Sunday
    out["month"] = local.month
    out["is_weekend"] = (local.dayofweek >= 5).astype(int)
    holidays = USFederalHolidayCalendar().holidays(start="2020-01-01", end="2030-12-31")
    out["is_holiday"] = local.tz_localize(None).normalize().isin(holidays).astype(int)

    for column in WEATHER:
        out[column] = weather[column].reindex(hours_utc).values

    # Same hour yesterday. If that hour isn't over yet (only the last hour of a live forecast),
    # use the hour just before it.
    yesterday = load.reindex(hours_utc - pd.Timedelta(hours=24)).values
    hour_before = load.reindex(hours_utc - pd.Timedelta(hours=25)).values
    out["load_yesterday_mw"] = np.where(np.isnan(yesterday), hour_before, yesterday)
    return out[FEATURES]
# ----------------------------------------------------------------------------------------------------------------


def read_csv(bucket, key, timeout=None):
    blob = bucket.blob(key)
    options = {} if timeout is None else {"timeout": timeout, "retry": None}
    if not blob.exists(**options):
        return None
    return pd.read_csv(io.BytesIO(blob.download_as_bytes(**options)))


def latest_weather(forecasts: pd.DataFrame) -> pd.DataFrame:
    """For every target hour, the NEWEST forecast that covers it."""
    forecasts["scraped_hour_utc"] = pd.to_datetime(forecasts["scraped_hour_utc"], utc=True)
    forecasts["target_hour_utc"] = pd.to_datetime(forecasts["target_hour_utc"], utc=True)
    forecasts = forecasts.sort_values(["target_hour_utc", "scraped_hour_utc"])
    newest = forecasts.drop_duplicates("target_hour_utc", keep="last").set_index("target_hour_utc")
    return newest


def forecast_range(bucket, card, X, preds, targets):
    """The low and high ends of your 80% range for each hour, plus how they were made.
    Returns (low, high, method), or (None, None, "none") when your model card asks for no range."""
    method = str(card.get("range_method", "none"))
    if method == "quantile_models":
        if not bucket.blob(LOW_MODEL_KEY).exists() or not bucket.blob(HIGH_MODEL_KEY).exists():
            raise ValueError("Your model card says quantile_models, but model_low.joblib or model_high.joblib is missing.")
        low_model = joblib.load(io.BytesIO(bucket.blob(LOW_MODEL_KEY).download_as_bytes()))
        high_model = joblib.load(io.BytesIO(bucket.blob(HIGH_MODEL_KEY).download_as_bytes()))
        low = low_model.predict(X[FEATURES])
        high = high_model.predict(X[FEATURES])
    elif method == "offsets_by_hour":
        offsets = card["range_offsets_mw"]
        if len(offsets["low"]) != 24 or len(offsets["high"]) != 24:
            raise ValueError("range_offsets_mw needs 24 low and 24 high offsets, one per Connecticut hour (0 = midnight).")
        local_hours = pd.DatetimeIndex(targets).tz_convert("America/New_York").hour
        low = preds + np.array(offsets["low"], dtype=float)[local_hours]
        high = preds + np.array(offsets["high"], dtype=float)[local_hours]
    else:
        return None, None, "none"

    # "range_widen": 1.3 stretches the range 30% around the expected value, no retraining (Lab 6: if the leaderboard
    # says only 65% of actual loads landed inside your 80% range, your range is too narrow)
    widen = float(card.get("range_widen", 1.0))
    low = preds - widen * (preds - low)
    high = preds + widen * (high - preds)
    # The expected value always sits inside its own range
    low = np.minimum(low, preds)
    high = np.maximum(high, preds)
    return low, high, method


def fill_inputs(X, load):
    """Honest gap filling (rare): a missing weather value takes its neighbor; a missing yesterday load the newest load."""
    X[WEATHER] = X[WEATHER].interpolate(limit_direction="both")
    X["load_yesterday_mw"] = X["load_yesterday_mw"].fillna(float(load.iloc[-1]))
    return X


def hrrr_run_tables(card, now):
    """The recent HRRR runs from the class file, newest last: a list of weather tables indexed by UTC hour.
    Returns an empty list when the file is missing or stale."""
    try:
        runs = pd.read_csv(HRRR_RUNS_URL)
    except Exception as err:
        logging.warning("HRRR runs not available: %s", err)
        return []
    runs["init_utc"] = pd.to_datetime(runs["init_utc"], utc=True)
    runs["hour_utc"] = pd.to_datetime(runs["hour_utc"], utc=True)
    inits = sorted(runs["init_utc"].unique())
    if len(inits) == 0 or pd.Timestamp(now) - pd.Timestamp(inits[-1]) > pd.Timedelta(hours=HRRR_MAX_AGE_HOURS):
        return []
    n_runs = int(card.get("hrrr_runs", 8))
    tables = []
    for init in inits[-n_runs:]:
        tables.append(runs[runs["init_utc"] == init].set_index("hour_utc")[WEATHER])
    return tables


def forest_range(bucket, card, X, model_bytes=None):
    """Final project: ONE model on the NWS forecast only. If model.predict(X) gives 3 columns, they are low, expected
    and high; otherwise the model is a quantile forest and is asked for its 10th, 50th and 90th percentiles. Each row is
    sorted so low <= expected <= high, then range_widen stretches low and high around the expected value.
    Returns (low, expected, high)."""
    if model_bytes is None:
        blob = bucket.blob(QRF_MODEL_KEY)
        if not blob.exists():
            raise ValueError("Your model card says " + str(card.get("range_method")) + ", but energy/models/model_qrf.joblib is missing.")
        model_bytes = blob.download_as_bytes()
    model = joblib.load(io.BytesIO(model_bytes))
    range_columns = card.get("range_features", FEATURES)
    range_X = X[range_columns]
    q = np.asarray(model.predict(range_X), dtype=float)
    if q.ndim != 2 or q.shape[1] != 3:
        q = np.asarray(model.predict(range_X, quantiles=[0.1, 0.5, 0.9]), dtype=float)
    q = np.sort(q, axis=1)
    low = q[:, 0]
    expected = q[:, 1]
    high = q[:, 2]
    widen = float(card.get("range_widen", 1.0))
    low = expected - widen * (expected - low)
    high = expected + widen * (high - expected)
    return low, expected, high


def pooled_range(bucket, card, targets, load, nws_weather, now):
    """Lab 6C: the quantile forest's 20 percentiles (2.5%, 7.5%, ..., 97.5%) for every HRRR run that covers an hour, pooled
    into one pile per hour; low, expected and high are the 10th, 50th and 90th percentile of the pile ("hazen": each
    value is the middle of its 5% slice, so a single run gives back exactly its own 10th, 50th and 90th).
    The model's uncertainty is inside each run's percentiles; the weather's is in how much the runs disagree.
    Returns (low, expected, high, info)."""
    if not bucket.blob(QRF_MODEL_KEY).exists():
        raise ValueError("Your model card says hrrr_qrf_pooled, but energy/models/model_qrf.joblib is missing.")
    qrf = joblib.load(io.BytesIO(bucket.blob(QRF_MODEL_KEY).download_as_bytes()))
    tables = hrrr_run_tables(card, now)
    weather_source = "hrrr"
    if len(tables) == 0:
        tables = [nws_weather]
        weather_source = "nws_fallback"
    piles = []
    for i in range(len(targets)):
        piles.append([])
    for table in tables:
        covered = np.asarray(targets.isin(table.index))
        if not covered.any():
            continue
        X = fill_inputs(make_features(targets[covered], table, load), load)
        if X[WEATHER].isna().any().any():
            continue
        q = qrf.predict(X[FEATURES], quantiles=POOL_QUANTILES)
        positions = np.where(covered)[0]
        for j in range(len(positions)):
            piles[positions[j]].extend(q[j])
    # an hour no HRRR run covers (should not happen) gets the NWS forecast
    empty = []
    for i in range(len(targets)):
        if len(piles[i]) == 0:
            empty.append(i)
    if len(empty) > 0:
        X = fill_inputs(make_features(targets[empty], nws_weather, load), load)
        q = qrf.predict(X[FEATURES], quantiles=POOL_QUANTILES)
        for j in range(len(empty)):
            piles[empty[j]].extend(q[j])
    low = np.zeros(len(targets))
    expected = np.zeros(len(targets))
    high = np.zeros(len(targets))
    runs_per_hour = []
    for i in range(len(targets)):
        low[i], expected[i], high[i] = np.quantile(piles[i], [0.1, 0.5, 0.9], method="hazen")
        runs_per_hour.append(len(piles[i]) // len(POOL_QUANTILES))
    widen = float(card.get("range_widen", 1.0))
    low = expected - widen * (expected - low)
    high = expected + widen * (high - expected)
    info = {"weather_source": weather_source, "hrrr_runs_read": len(tables) if weather_source == "hrrr" else 0,
            "runs_per_hour_min": int(min(runs_per_hour)), "runs_per_hour_max": int(max(runs_per_hour))}
    return low, expected, high, info


def lead1_raw_key(issued_at):
    stamp = pd.Timestamp(issued_at).strftime("%Y%m%dT%H%M%SZ")
    return f"{RAW_LEAD1_PREFIX}/{stamp}.json"


def previous_raw_p50(bucket, entry, current_version):
    if entry["model_version"] != current_version:
        # The activation notebook only permits the exact uncorrected parent.
        return float(entry["predicted_load_mw"])
    blob = bucket.blob(lead1_raw_key(entry["issued_at_utc"]))
    if not blob.exists(timeout=3, retry=None):
        return np.nan
    raw = json.loads(blob.download_as_text(timeout=3, retry=None))
    if (
        raw.get("model_version") != current_version
        or pd.Timestamp(raw.get("issued_at_utc")) != entry["issued_at_utc"]
        or pd.Timestamp(raw.get("target_hour_utc")) != entry["target_hour_utc"]
    ):
        return np.nan
    return float(raw["raw_p50_mw"])


def recent_completed_actuals(load_table, now):
    issue_hour = pd.Timestamp(now).floor("h")
    hours = pd.date_range(end=issue_hour - pd.Timedelta(hours=1), periods=3, freq="h")
    required_columns = {"hour_utc", "load_mw_5min_avg", "n_intervals", "scraped_at_utc"}
    if not required_columns.issubset(load_table):
        return None
    actual = load_table.loc[load_table["hour_utc"].isin(hours)].set_index("hour_utc").sort_index()
    if not actual.index.equals(hours):
        return None
    latest_scrape = pd.to_datetime(actual["scraped_at_utc"], errors="coerce", utc=True)
    complete = pd.to_numeric(actual["n_intervals"], errors="coerce").eq(12)
    actual_mw = pd.to_numeric(actual["load_mw_5min_avg"], errors="coerce").to_numpy()
    if not (complete & latest_scrape.le(now) & latest_scrape.ge(actual.index + pd.Timedelta(hours=1))).all():
        return None
    if not np.isfinite(actual_mw).all():
        return None
    return pd.Series(actual_mw, index=hours)


def lead1_adjustment(bucket, actual, history, model_version, parent_version, info):
    hours = actual.index
    info["lead1_correction_status"] = "waiting_for_raw_forecasts"
    if history is None:
        return 0.0
    columns = ["issued_at_utc", "target_hour_utc", "model_version", "predicted_load_mw"]
    versions = [model_version, parent_version] if parent_version else [model_version]
    eligible = (
        pd.to_numeric(history["lead_hours"], errors="coerce").eq(1)
        & history["range_method"].eq("range_model")
        & history["model_version"].isin(versions)
    )
    recent = history.loc[eligible, columns].copy()
    for name in ["issued_at_utc", "target_hour_utc"]:
        recent[name] = pd.to_datetime(recent[name], errors="coerce", utc=True)
    recent = recent.loc[
        recent["target_hour_utc"].isin(hours)
        & recent["issued_at_utc"].dt.floor("h").eq(recent["target_hour_utc"] - pd.Timedelta(hours=1))
    ]
    recent = recent.sort_values("issued_at_utc", kind="stable").drop_duplicates("target_hour_utc", keep="last")
    recent = recent.sort_values("target_hour_utc")
    if not pd.DatetimeIndex(recent["target_hour_utc"]).equals(hours):
        return 0.0
    raw_mw = np.array([previous_raw_p50(bucket, row, model_version) for _, row in recent.iterrows()])
    if not np.isfinite(raw_mw).all():
        return 0.0
    adjustment = float(np.clip(0.5 * (actual.to_numpy() - raw_mw).mean(), -150, 150))
    info.update(lead1_correction_status="applied", lead1_residuals_used=len(raw_mw),
                lead1_parent_forecasts_used=int(recent["model_version"].ne(model_version).sum()),
                lead1_adjustment_mw=round(adjustment, 3))
    return adjustment


def load_precision_bundle(bucket, sha):
    global _bundle_cache
    if not isinstance(sha, str) or not PRECISION_SHA.fullmatch(sha):
        raise ValueError("Expected a full SHA-256 digest for the precision bundle.")
    cache_key = (bucket.name, sha)
    with _bundle_lock:
        if _bundle_cache is not None and _bundle_cache[0] == cache_key:
            return _bundle_cache[1]
        _bundle_cache = None
        key = f"{PRECISION_HISTORY}/precision_v1_{sha}.joblib"
        with tempfile.TemporaryDirectory(prefix="precision-") as directory:
            filename = os.path.join(directory, "model.joblib")
            bucket.blob(key).download_to_filename(filename, timeout=90)
            with open(filename, "rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != sha:
                    raise ValueError("Precision bundle digest does not match the selected model.")
            bundle = joblib.load(filename)
        if not isinstance(bundle, dict) or bundle.get("schema_version") != 1:
            raise ValueError("Unsupported precision bundle schema.")
        _bundle_cache = cache_key, bundle
        return bundle


def publish_forecast(bucket, out, now, summary, dry_run, old=None, history_read=False, raw_record=None):
    if dry_run:
        summary["dry_run"] = True
        return summary

    csv_text = out.to_csv(index=False)
    bucket.blob(LATEST_KEY).upload_from_string(csv_text, content_type="text/csv")
    bucket.blob(f"{HISTORY_PREFIX}/{now.strftime('%Y%m%dT%H%M%SZ')}.csv").upload_from_string(csv_text, content_type="text/csv")
    if not history_read:
        old = read_csv(bucket, MASTER_KEY)
    master = out if old is None else pd.concat([old, out], ignore_index=True)
    bucket.blob(MASTER_KEY).upload_from_string(master.to_csv(index=False), content_type="text/csv")
    if raw_record is not None:
        try:
            bucket.blob(lead1_raw_key(now)).upload_from_string(json.dumps(raw_record), content_type="application/json", timeout=3, retry=None)
            summary["lead1_raw_saved"] = True
        except Exception as err:
            logging.warning("Could not archive raw lead-1 forecast: %s", err)
    summary["latest_key"] = LATEST_KEY
    summary["master_rows"] = int(len(master))
    return summary


def precision_rows(bucket, sha, model_version, now, targets, forecasts, load_table, candidate):
    if len(targets) != 24:
        raise ValueError("The precision model requires exactly 24 hourly targets.")
    bundle = load_precision_bundle(bucket, sha)
    diagnostics = {}
    bands = np.asarray(predict_24h(
        bundle, pd.Timestamp(now).floor("h"), forecasts, load_table, as_of=now, diagnostics=diagnostics,
    ))
    if bands.shape != (24, 3) or not np.isfinite(bands).all() or (np.diff(bands, axis=1) < 0).any():
        raise ValueError("The precision model did not return 24 ordered, finite bands.")
    if candidate and diagnostics["short_experts_used"] != 4:
        raise ValueError("The live data only supports the basic 1h model. Retry after complete telemetry arrives.")
    low, mid, high = bands.T
    out = pd.DataFrame({
        "issued_at_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "target_hour_utc": targets.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "lead_hours": np.arange(1, 25),
        "predicted_low_mw": np.round(low, 1),
        "predicted_load_mw": np.round(mid, 1),
        "predicted_high_mw": np.round(high, 1),
        "model_version": model_version,
        "range_method": "range_model",
    })
    return out, {
        "status": "ok",
        "forecast_implementation": IMPLEMENTATION,
        "precision_status": "candidate_ready" if candidate else "active",
        "precision_bundle_sha256": sha,
        "model_version": model_version,
        "issued_at_utc": out.issued_at_utc.iloc[0],
        "first_target_utc": out.target_hour_utc.iloc[0],
        "last_target_utc": out.target_hour_utc.iloc[-1],
        "valid_rows": len(out),
        "lead_path_counts": {"short_stack": 1, "recent_direct": 2, "weekday_blend": 21},
        **diagnostics,
        "weather_source": "nws",
        "range_method": "range_model",
        "range_error": "",
        "avg_range_width_mw": round(float(np.mean(high-low)), 1),
    }


def previous_precision_card(bucket, card):
    key = card.get("predecessor_model_card_key", "")
    if not isinstance(key, str) or not key.startswith(f"{PRECISION_HISTORY}/model_card_before_precision_"):
        raise ValueError("The precision fallback card location is invalid.")
    previous = json.loads(bucket.blob(key).download_as_text(timeout=15))
    if previous.get("trained_at") != card.get("precision_base_version") or previous.get("precision_model"):
        raise ValueError("The precision fallback card does not match the prior model.")
    return previous


def run_once(dry_run: bool = False, candidate_sha=None) -> dict:
    if candidate_sha is not None and not dry_run:
        raise ValueError("A staged candidate can only be invoked in dry-run mode.")
    bucket = storage.Client(project=PROJECT_ID).bucket(GCS_BUCKET)
    card = {}
    if bucket.blob(CARD_KEY).exists():
        card = json.loads(bucket.blob(CARD_KEY).download_as_text())
    precision_config = card.get("precision_model")
    point_model = bucket.blob(MODEL_KEY)
    if candidate_sha is None and precision_config is None and not point_model.exists():
        return {"status": "no_model", "message": f"Upload your model to gs://{GCS_BUCKET}/{MODEL_KEY} (Lab 5, Part 7)."}

    forecasts = read_csv(bucket, WEATHER_KEY)
    if forecasts is None or len(forecasts) == 0:
        return {"status": "no_weather_data", "message": "scraper-weather-forecast has not written its master yet."}
    load_table = read_csv(bucket, LOAD_KEY)
    if load_table is None or len(load_table) == 0:
        return {"status": "no_load_data", "message": "No ISO-NE load yet: add the ISO_NE_USERNAME and ISO_NE_PASSWORD "
                "repository secrets, re-run 'Deploy scraper-isone', and wait for its next run (:15)."}
    load_table["hour_utc"] = pd.to_datetime(load_table["hour_utc"], utc=True)
    load = load_table.set_index("hour_utc")["load_mw_5min_avg"].sort_index()

    now = datetime.now(timezone.utc)
    this_hour = pd.Timestamp(now).floor("h")
    targets = pd.date_range(this_hour + pd.Timedelta(hours=1), periods=HOURS_AHEAD, freq="h")
    precision_info = {"precision_status": "legacy"}
    if candidate_sha is not None or precision_config is not None:
        try:
            if candidate_sha is not None:
                sha = candidate_sha
                version = "staged-candidate"
            else:
                if not isinstance(precision_config, dict) or precision_config.get("schema_version") != 1:
                    raise ValueError("Invalid active precision model configuration.")
                sha = precision_config.get("bundle_sha256")
                version = str(card["trained_at"])
            precision, result = precision_rows(bucket, sha, version, now, targets, forecasts, load_table, candidate_sha is not None)
        except Exception as err:
            logging.warning("Precision forecast unavailable: %s", err)
            message = str(err)[:220]
            if candidate_sha is not None:
                return {"status": "precision_candidate_failed", "dry_run": True, "precision_status": "candidate_failed", "range_error": message}
            precision_info = {"precision_status": "fallback", "precision_error": message}
            card = previous_precision_card(bucket, card)
            if not point_model.exists():
                return {"status": "no_model", **precision_info}
        else:
            return publish_forecast(bucket, precision, now, result, dry_run)

    model = joblib.load(io.BytesIO(point_model.download_as_bytes()))
    model_version = str(card.get("trained_at", "unknown"))
    config = card.get("live_residual_correction")
    correction_info = {
        "forecast_implementation": IMPLEMENTATION,
        "lead1_correction_status": "disabled",
        "lead1_adjustment_mw": 0.0,
        "lead1_residuals_used": 0,
        "lead1_parent_forecasts_used": 0,
        "lead1_raw_saved": False,
    }
    configured = isinstance(config, dict) and config.get("mode") == CORRECTION_MODE
    range_bytes = None
    weather = latest_weather(forecasts)
    X = make_features(targets, weather, load)

    # Honest gap filling (rare): a missing weather value takes its neighbor; a missing yesterday load takes the newest load
    filled_weather = int(X[WEATHER].isna().sum().sum())
    X[WEATHER] = X[WEATHER].interpolate(limit_direction="both")
    filled_load = int(X["load_yesterday_mw"].isna().sum())
    X["load_yesterday_mw"] = X["load_yesterday_mw"].fillna(float(load.iloc[-1]))
    if X[WEATHER].isna().any().any():
        return {"status": "no_weather_data", "message": "The weather forecast does not cover the next 24 hours yet."}

    preds = model.predict(X[FEATURES])
    range_error = ""
    pool_info = {}
    try:                         # a broken range never costs you your expected-value forecast
        if str(card.get("range_method", "none")) in ["range_model", "quantile_forest"]:
            range_columns = card.get("range_features", FEATURES)
            X_range = X
            if "solar_proxy" in range_columns:
                completed_load = load.loc[load.index < this_hour]
                X_range = add_range_features(X, weather, completed_load)
                if X_range[range_columns].isna().any().any():
                    raise ValueError("An expanded range-model input is missing.")
            if configured and card.get("range_method") == "range_model":
                range_bytes = bucket.blob(QRF_MODEL_KEY).download_as_bytes()
            low, model_expected, high = forest_range(bucket, card, X_range, range_bytes)
            preds = model_expected             # the expected value is the model's middle column (its median)
            range_method = str(card.get("range_method"))
        elif str(card.get("range_method", "none")) == "hrrr_qrf_pooled":
            low, pooled_expected, high, pool_info = pooled_range(bucket, card, targets, load, weather, now)
            preds = pooled_expected            # the expected value is the middle of the pooled pile
            range_method = "hrrr_qrf_pooled"
            if pool_info["weather_source"] != "hrrr":
                range_method = "hrrr_qrf_pooled_nws"
        else:
            low, high, range_method = forecast_range(bucket, card, X, preds, targets)
    except Exception as err:
        low, high, range_method = None, None, "error"
        range_error = str(err)[:300]
    if low is None:
        low = np.full(len(preds), np.nan)
        high = np.full(len(preds), np.nan)
    raw_record = None
    old = None
    history_read = False
    if config is not None:
        correction_info["lead1_correction_status"] = "invalid_configuration"
    if configured:
        correction_info["lead1_correction_status"] = "range_unavailable"
        raw_band = [low[0], preds[0], high[0]]
        if range_method == "range_model" and np.isfinite(raw_band).all() and np.all(np.diff(raw_band) >= 0):
            correction_info["lead1_correction_status"] = "base_model_mismatch"
            base_matches = range_bytes is not None and hashlib.sha256(range_bytes).hexdigest() == config.get("base_model_sha256")
            if base_matches:
                raw_record = {
                    "issued_at_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "target_hour_utc": targets[0].strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "model_version": model_version,
                    "raw_p50_mw": float(preds[0]),
                }
                parent = config.get("parent_model_version")
                # The current model never qualifies as its own uncorrected parent.
                parent = parent if isinstance(parent, str) and parent != model_version else None
                correction_info["lead1_correction_status"] = "waiting_for_actuals"
                try:
                    actual = recent_completed_actuals(load_table, now)
                    if actual is not None:
                        old = read_csv(bucket, MASTER_KEY, timeout=3)
                        history_read = True
                        adjustment = lead1_adjustment(bucket, actual, old, model_version, parent, correction_info)
                        low[0] += adjustment
                        preds[0] += adjustment
                        high[0] += adjustment
                except Exception as err:
                    logging.warning("Lead-1 correction unavailable: %s", err)
                    correction_info["lead1_correction_status"] = "unavailable"
    out = pd.DataFrame({"issued_at_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "target_hour_utc": targets.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "lead_hours": np.arange(1, HOURS_AHEAD + 1),
                        "predicted_low_mw": np.round(low, 1),
                        "predicted_load_mw": np.round(preds, 1),
                        "predicted_high_mw": np.round(high, 1),
                        "model_version": model_version,
                        "range_method": range_method})
    summary = {"status": "ok", "model_version": model_version, "first_target_utc": out["target_hour_utc"].iloc[0],
               "last_target_utc": out["target_hour_utc"].iloc[-1], "newest_load_hour_utc": load.index.max().isoformat(),
               "min_mw": float(out["predicted_load_mw"].min()), "max_mw": float(out["predicted_load_mw"].max()),
               "range_method": range_method,
               "avg_range_width_mw": None if low is None or np.isnan(low).all() else round(float(np.mean(high - low)), 1),
               "range_error": range_error,
               "filled_weather_values": filled_weather, "filled_load_values": filled_load}
    summary.update(pool_info)
    summary.update(correction_info)
    summary.update(precision_info)
    return publish_forecast(bucket, out, now, summary, dry_run, old, history_read, raw_record)


def forecast_24h_http(request):
    try:
        body = request.get_json(silent=True)
        body = {} if body is None else body
        if not isinstance(body, dict) or not isinstance(body.get("dry_run", False), bool):
            return (json.dumps({"status": "invalid_forecast_request", "forecast_implementation": IMPLEMENTATION}), 400, {"Content-Type": "application/json"})
        candidate_sha = body.get("precision_bundle_sha256")
        dry_run = body.get("dry_run", False) is True
        if candidate_sha is not None and (not dry_run or not isinstance(candidate_sha, str) or not PRECISION_SHA.fullmatch(candidate_sha)):
            return (json.dumps({"status": "invalid_precision_request", "forecast_implementation": IMPLEMENTATION}), 400, {"Content-Type": "application/json"})
        result = run_once(dry_run=dry_run, candidate_sha=candidate_sha)
        result.setdefault("forecast_implementation", IMPLEMENTATION)
        logging.info("Precision status=%s short_experts=%s error=%s version=%s",
                     result.get("precision_status"), result.get("short_experts_used"),
                     result.get("precision_error") or result.get("range_error"), result.get("model_version"))
        logging.info("Forecast implementation=%s lead1_status=%s adjustment_mw=%s model_version=%s residuals_used=%s parent_forecasts=%s raw_saved=%s",
                     IMPLEMENTATION, result.get("lead1_correction_status"), result.get("lead1_adjustment_mw"),
                     result.get("model_version"), result.get("lead1_residuals_used"),
                     result.get("lead1_parent_forecasts_used"), result.get("lead1_raw_saved"))
        logging.info(json.dumps(result)[:500])
        return (json.dumps(result), 200, {"Content-Type": "application/json"})
    except Exception as e:
        logging.error("Error: %s\n%s", e, traceback.format_exc())
        return (json.dumps({"status": "error", "error": str(e)}), 500, {"Content-Type": "application/json"})
