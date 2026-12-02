"""Issue-time prediction for the frozen Connecticut precision load model."""

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from threadpoolctl import threadpool_limits

from final_features import THERMAL, add_solar_proxy


LOCAL = "America/New_York"
HOUR = pd.Timedelta(hours=1)
SCHEMA_VERSION = 1
WEATHER = ["temp_f", "dewpoint_f", "rel_humidity_pct", "wind_speed_mph", "cloud_cover_pct"]
CALENDAR = ["hour", "day_of_week", "month", "is_weekend", "is_holiday"]
BASE_COLUMNS = CALENDAR + WEATHER + ["load_yesterday_mw"] + THERMAL + ["solar_proxy"]
LAGS = ["completed_load_mw", "completed_load_change_1h_mw", "completed_load_change_3h_mw"]
RICH = [
    "complete_change_2h", "complete_change_6h", "complete_diff_24h", "complete_diff_48h",
    "prev_day_delta_2h", "prev_2day_delta_2h", "last_week_delta_2h",
    "regular_analog_delta_2h", "same_weekday_analog_delta_2h", "annual_day_sin", "annual_day_cos",
]
REFERENCE = "load_same_weekday_nonholiday_mw"
DELTA_COLUMNS = ["different_temp_from_week_ago_f", "different_load_from_week_ago_mw"]
SHORT_NAMES = ("baseline_delta", "rich_delta", "analog_residual")


def completed_load(load_table, issue_hour, as_of):
    """Select telemetry for hours complete at issue and recorded by publication."""
    needed = ["hour_utc", "load_mw_5min_avg", "n_intervals", "scraped_at_utc"]
    if not set(needed).issubset(load_table):
        raise ValueError("Complete ISO-NE hourly telemetry fields are required.")
    data = load_table[needed].copy()
    data["hour_utc"] = pd.to_datetime(data["hour_utc"], errors="coerce", utc=True)
    data["scraped_at_utc"] = pd.to_datetime(data["scraped_at_utc"], errors="coerce", utc=True)
    data["load_mw_5min_avg"] = pd.to_numeric(data["load_mw_5min_avg"], errors="coerce")
    data = data.loc[
        data["hour_utc"].lt(issue_hour)
        & data["scraped_at_utc"].ge(data["hour_utc"] + HOUR)
        & data["scraped_at_utc"].le(as_of)
        & pd.to_numeric(data["n_intervals"], errors="coerce").eq(12)
        & np.isfinite(data["load_mw_5min_avg"])
    ]
    latest = data.sort_values("scraped_at_utc", kind="stable").drop_duplicates("hour_utc", keep="last")
    return latest.set_index("hour_utc")["load_mw_5min_avg"].sort_index()


def asof_weather(weather, as_of):
    """Select the latest weather records available by publication time."""
    table = weather.copy()
    if "target_hour_utc" in table:
        table.index = pd.DatetimeIndex(pd.to_datetime(table.pop("target_hour_utc"), utc=True))
    elif isinstance(table.index, pd.DatetimeIndex):
        table.index = pd.DatetimeIndex(pd.to_datetime(table.index, utc=True))
    else:
        raise ValueError("Weather must be indexed by UTC target hour.")
    for name in ("issued_at_utc", "scraped_hour_utc"):
        if name in table:
            timestamps = pd.to_datetime(table[name], errors="coerce", utc=True)
            table[name] = timestamps
            table = table.loc[timestamps.le(as_of)]
    if "scraped_hour_utc" in table:
        order = ["scraped_hour_utc"]
        if "issued_at_utc" in table:
            order.append("issued_at_utc")
        table = table.sort_values(order, kind="stable")
    if not set(WEATHER).issubset(table):
        raise ValueError("Weather is missing required Bradley fields.")
    result = table.loc[~table.index.duplicated(keep="last"), WEATHER].sort_index()
    return result.apply(pd.to_numeric, errors="coerce")


def wall_clock(index):
    return index.tz_convert(LOCAL).tz_localize(None)


def clock_to_utc(wall_times):
    # Use standard time on the ambiguous repeated hour, as in the backtest.
    return wall_times.tz_localize(LOCAL, ambiguous=False, nonexistent="NaT").tz_convert("UTC")


def named_holidays(wall_times, days_back):
    return USFederalHolidayCalendar().holidays(
        wall_times.min().normalize() - pd.Timedelta(days=days_back),
        wall_times.max().normalize(),
        return_name=True,
    )


def comparable_load(targets, load, fallback):
    wall = wall_clock(targets)
    holidays = named_holidays(wall, days_back=28)
    thanksgiving = holidays[holidays.eq("Thanksgiving Day")].index
    skip = holidays.index.union(thanksgiving + pd.Timedelta(days=1))
    reference = np.full(len(targets), np.nan)
    for weeks in (1, 2, 3):
        previous_clock = wall - pd.Timedelta(weeks=weeks)
        values = load.reindex(clock_to_utc(previous_clock)).to_numpy()
        use = ~np.isfinite(reference) & np.isfinite(values) & ~previous_clock.normalize().isin(skip)
        reference[use] = values[use]
    return np.where(np.isfinite(reference), reference, fallback)


def temperature_history(weather, observed_temperature, issue_hour):
    """Prefer complete observed temperatures when supplied by an as-of replay."""
    temperature = weather["temp_f"]
    if observed_temperature is None:
        return temperature
    observed = observed_temperature.copy()
    observed.index = pd.DatetimeIndex(pd.to_datetime(observed.index, utc=True))
    if not observed.index.is_unique:
        raise ValueError("Observed temperature has duplicate UTC hours.")
    # The caller supplies observations known by publication. This also excludes
    # the current incomplete hourly label and every forecast target.
    observed = pd.to_numeric(observed.loc[observed.index < issue_hour], errors="coerce")
    return observed.combine_first(temperature)


def base_features(targets, issue_hour, weather, historical_temperature, load):
    local = targets.tz_convert(LOCAL)
    wall = wall_clock(targets)
    holidays = named_holidays(wall, days_back=0)
    result = weather.reindex(targets).copy()
    result["hour"] = local.hour
    result["day_of_week"] = local.dayofweek
    result["month"] = local.month
    result["is_weekend"] = (local.dayofweek >= 5).astype(int)
    result["is_holiday"] = wall.normalize().isin(holidays.index).astype(int)
    yesterday = targets - 24*HOUR
    cutoff_safe = yesterday.where(yesterday < issue_hour, yesterday - HOUR)
    result["load_yesterday_mw"] = load.reindex(cutoff_safe).to_numpy()
    history = np.stack([
        historical_temperature.reindex(targets - back*HOUR).to_numpy() for back in range(1,25)
    ])
    result["temp_3h_ago_f"] = history[2]
    result["temp_avg_prev24h_f"] = np.mean(history, axis=0)
    return add_solar_proxy(result, targets)[BASE_COLUMNS]


def with_recent(features, anchor_hour, load):
    def offset(hours):
        return load.get(anchor_hour - hours*HOUR, np.nan)

    anchor = offset(0)
    result = features.copy()
    result["completed_load_mw"] = anchor
    result["completed_load_change_1h_mw"] = anchor - offset(1)
    result["completed_load_change_3h_mw"] = anchor - offset(3)
    return result


def dated_group(wall, holidays, thanksgiving):
    day = np.asarray(wall.dayofweek)
    group = np.select([day == 0, day == 4, day == 5, day == 6], [0, 2, 3, 4], default=1)
    exceptional = holidays.union(thanksgiving + pd.Timedelta(days=1))
    return np.where(wall.normalize().isin(exceptional), 5, group)


def short_features(base, issue_hour, load):
    anchor_hour = issue_hour - HOUR
    result = with_recent(base, anchor_hour, load)
    anchor = result["completed_load_mw"].to_numpy()
    for lag in (2, 6):
        result[f"complete_change_{lag}h"] = anchor - load.get(anchor_hour - lag*HOUR, np.nan)
    for lag in (24, 48):
        result[f"complete_diff_{lag}h"] = anchor - load.get(anchor_hour - lag*HOUR, np.nan)
    wall = wall_clock(base.index)
    holidays = named_holidays(wall, days_back=30)
    thanksgiving = holidays[holidays.eq("Thanksgiving Day")].index
    group = dated_group(wall, holidays.index, thanksgiving)
    same_type_sum = np.zeros(len(wall))
    same_type_weight = np.zeros(len(wall))
    exact_day_sum = np.zeros(len(wall))
    exact_day_weight = np.zeros(len(wall))
    day_features = {1: "prev_day_delta_2h", 2: "prev_2day_delta_2h", 7: "last_week_delta_2h"}
    for days in range(1, 29):
        historical = wall - pd.Timedelta(days=days)
        past = clock_to_utc(historical)
        delta = load.reindex(past).to_numpy() - load.reindex(past - 2*HOUR).to_numpy()
        if days in day_features:
            result[day_features[days]] = delta
        historic_group = dated_group(historical, holidays.index, thanksgiving)
        usable = np.isfinite(delta) & (historic_group != 5)
        same_type = usable & (historic_group == group)
        exact_day = usable & (historical.dayofweek == wall.dayofweek)
        weight = np.exp(-days/9)
        same_type_sum += np.where(same_type, delta*weight, 0)
        same_type_weight += same_type*weight
        exact_day_sum += np.where(exact_day, delta*weight, 0)
        exact_day_weight += exact_day*weight
    daily = result["prev_day_delta_2h"].fillna(result["prev_2day_delta_2h"]).fillna(0)
    for name in day_features.values():
        result[name] = result[name].fillna(daily)
    fallback = daily.to_numpy()
    result["regular_analog_delta_2h"] = np.divide(
        same_type_sum, same_type_weight, out=fallback.copy(), where=same_type_weight > 0
    )
    result["same_weekday_analog_delta_2h"] = np.divide(
        exact_day_sum, exact_day_weight, out=fallback.copy(), where=exact_day_weight > 0
    )
    angle = 2*np.pi*wall.dayofyear.to_numpy()/365.25
    result["annual_day_sin"] = np.sin(angle)
    result["annual_day_cos"] = np.cos(angle)
    return result, group


def valid_bands(predicted, count):
    array = np.asarray(predicted, dtype=float)
    if array.shape != (count, 3) or not np.isfinite(array).all() or (np.diff(array, axis=1) < 0).any():
        raise ValueError("Invalid precision forecast bands.")
    return array


def model_band(model, inputs, required, label):
    values = inputs[required]
    if not np.isfinite(values.to_numpy()).all():
        missing = values.columns[~np.isfinite(values.to_numpy()).all(axis=0)].tolist()
        raise ValueError(f"Incomplete {label} input: {', '.join(missing)}")
    return valid_bands(model.predict(values), len(values))


def similar_band(neighbor, features, group, load, issue_hour, anchor):
    near_time = features.index[0].tz_convert(LOCAL)
    anchor_time = issue_hour - HOUR
    clues = [anchor]
    clues.extend(anchor - load.get(anchor_time - lag*HOUR, np.nan) for lag in (1, 2, 3, 4, 6, 9))
    names = [
        "complete_diff_24h", "prev_day_delta_2h", "same_weekday_analog_delta_2h",
        "annual_day_sin", "annual_day_cos", "temp_f", "temp_avg_prev24h_f", "cloud_cover_pct",
    ]
    clues.extend(features[name].iloc[0] for name in names)
    scale = np.array([320,70,120,155,200,235,290,210,140,105,.85,.85,12,11,90])
    target = np.asarray(clues)/scale
    if not np.isfinite(target).all():
        return np.full(3,np.nan)
    timestamps = pd.to_datetime(neighbor["target_ns"], utc=True)
    past = timestamps < issue_hour
    local_clock = timestamps.tz_convert(LOCAL).hour
    library = np.asarray(neighbor["features"])
    actual = np.asarray(neighbor["actual"])
    start = np.asarray(neighbor["anchor"])
    candidates = (past & (local_clock == near_time.hour) & np.isfinite(library).all(axis=1)
                  & np.isfinite(actual) & np.isfinite(start))
    history = library[candidates]
    if len(history) < 11:
        return np.full(3,np.nan)
    labels = np.asarray(neighbor["day_group"])[candidates]
    age = (timestamps.max() - timestamps[candidates])/pd.Timedelta(days=730)
    costs = ((history - target)**2).mean(axis=1)
    costs += np.where(labels == group, 0, np.where((labels < 3) & (group < 3), .19, .65))
    costs += .08*np.asarray(age)
    count = min(len(history), 40)
    matched = np.argpartition(costs, count - 1)[:count]
    costs = costs[matched]
    changes = (actual[candidates] - start[candidates])[matched]
    order = np.argsort(changes, kind="stable")
    weights = np.exp(-(costs - costs.min())/.20)[order]
    positions = (np.cumsum(weights) - weights*.5)/weights.sum()
    return np.interp([.1,.5,.9], positions, changes[order]) + anchor


def calibrated_band(band, interval_models, timestamp, anchor, recent_ramp):
    low, mid, high = band
    lower_span, upper_span = np.maximum([mid - low, high - mid], 15)
    change = mid - anchor
    local = timestamp.tz_convert(LOCAL)
    angle = 2*np.pi*local.hour/24
    features = [[lower_span, upper_span, mid, change, abs(change), recent_ramp,
                 np.sin(angle), np.cos(angle), local.dayofweek >= 5, local.month]]
    scale = np.clip([model.predict(features)[0] for model in interval_models], .25, 2.5)
    lower, upper = np.maximum(scale*[lower_span,upper_span], 14)
    return np.array([mid - lower, mid, mid + upper])


def short_band(bundle, features, issue_hour, load, diagnostics=None):
    frame, group = short_features(features, issue_hour, load)
    anchor = frame["completed_load_mw"].iloc[0]
    basic = model_band(bundle["short_models"]["baseline_delta"], frame, BASE_COLUMNS + LAGS, "1h base")[0]
    basic = basic + anchor
    plausible = [basic]
    if np.isfinite(frame[RICH].to_numpy()).all():
        middle = model_band(
            bundle["short_models"]["rich_delta"], frame, BASE_COLUMNS + LAGS + RICH, "1h expanded"
        )[0]
        template = .5*frame["regular_analog_delta_2h"].iloc[0] + .5*frame["same_weekday_analog_delta_2h"].iloc[0]
        corrected = model_band(
            bundle["short_models"]["analog_residual"], frame, BASE_COLUMNS + LAGS + RICH, "1h comparable"
        )[0]
        nearest = similar_band(bundle["neighbor"], frame, group[0], load, issue_hour, anchor)
        plausible.extend((middle + anchor, corrected + (anchor + template), nearest))
    local = frame.index[0].tz_convert(LOCAL)
    bucket = local.hour//6 + 4*(local.dayofweek >= 5)
    weights = np.asarray(bundle["short_weights"])[bucket]
    # The historical implementation uses its basic delta for the entire blend
    # when one of the experts lacks required history.
    if len(plausible) == 4 and np.isfinite(plausible).all():
        raw = weights @ np.stack(plausible)
        experts_used = 4
    else:
        raw = basic
        experts_used = 1
    if diagnostics is not None:
        diagnostics["short_experts_used"] = experts_used
    return calibrated_band(
        raw, bundle["interval_models"], frame.index[0], anchor, frame["completed_load_change_1h_mw"].iloc[0]
    )


def long_bands(bundle, features, load, temperature):
    long_input = features.copy()
    long_input[REFERENCE] = comparable_load(long_input.index, load, long_input["load_yesterday_mw"].to_numpy())
    columns = BASE_COLUMNS + [REFERENCE]
    level = model_band(bundle["long_level"], long_input, columns, "4–24h level")
    long_input["different_temp_from_week_ago_f"] = (
        long_input["temp_f"] - temperature.reindex(long_input.index - 7*24*HOUR).to_numpy()
    )
    long_input["different_load_from_week_ago_mw"] = long_input["load_yesterday_mw"] - long_input[REFERENCE]
    deviation = model_band(bundle["long_delta"], long_input, columns + DELTA_COLUMNS, "4–24h difference")
    return (level + (deviation + long_input[REFERENCE].to_numpy()[:, None]))/2


def predict_24h(bundle, issue_hour, weather, load_table, *, as_of=None, observed_temperature=None, diagnostics=None):
    """Return sorted low, midpoint and high forecasts for issue +1 through +24h.

    Live input is the existing Bradley NWS weather master and ISO-NE hourly
    master. A historical replay may pass a selected HRRR vintage and an
    as-of-screened observed temperature series.
    """
    if bundle.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported precision model schema.")
    issue_hour = pd.Timestamp(issue_hour)
    if issue_hour.tzinfo is None:
        raise ValueError("The issue hour must include a time zone.")
    issue_hour = issue_hour.tz_convert("UTC")
    as_of = issue_hour + pd.Timedelta(minutes=20) if as_of is None else pd.Timestamp(as_of)
    if as_of.tzinfo is None or as_of.tz_convert("UTC").floor("h") != issue_hour:
        raise ValueError("Publication must fall within the supplied issue hour.")
    as_of = as_of.tz_convert("UTC")
    targets = pd.date_range(issue_hour + HOUR, periods=24, freq="h")
    load = completed_load(load_table, issue_hour, as_of)
    forecast_weather = asof_weather(weather, as_of)
    temperature = temperature_history(forecast_weather, observed_temperature, issue_hour)
    features = base_features(targets, issue_hour, forecast_weather, temperature, load)
    bands = np.empty((24, 3))
    with threadpool_limits(limits=1, user_api="openmp"):
        bands[0] = short_band(bundle, features.iloc[:1], issue_hour, load, diagnostics)
        for lead in (2, 3):
            inputs = with_recent(features.iloc[lead-1:lead], issue_hour - HOUR, load)
            bands[lead-1] = model_band(bundle["lead_models"][lead], inputs, BASE_COLUMNS + LAGS, f"{lead}h")
        bands[3:] = long_bands(bundle, features.iloc[3:], load, temperature)
    return valid_bands(bands, 24)
