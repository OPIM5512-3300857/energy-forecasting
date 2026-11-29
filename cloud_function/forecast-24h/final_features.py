import numpy as np
import pandas as pd

THERMAL = ["temp_3h_ago_f", "temp_avg_prev24h_f"]
LOAD_LAGS = ["load_48h_mw", "load_168h_mw"]
WEATHER_SHAPE = ["heating_degrees", "cooling_degrees", "day_of_year"]
HVN_WEATHER = ["hvn_temp_f", "hvn_dewpoint_f"]


SOLAR_FEATURE = "solar_proxy"


def add_solar_proxy(X, target_utc):
    """Add a unitless daylight proxy from solar geometry and cloud fraction."""
    out = X.copy()
    target = pd.DatetimeIndex(pd.to_datetime(target_utc, utc=True))
    minutes = target.hour.to_numpy() * 60 + target.minute.to_numpy()
    gamma = 2 * np.pi * (target.dayofyear.to_numpy() - 1 + (minutes / 60 - 12) / 24)
    gamma = gamma / np.where(target.is_leap_year, 366, 365)
    equation_minutes = 229.18 * (
        0.000075 + 0.001868 * np.cos(gamma) - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2 * gamma) - 0.040849 * np.sin(2 * gamma)
    )
    declination = (
        0.006918 - 0.399912 * np.cos(gamma) + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2 * gamma) + 0.000907 * np.sin(2 * gamma)
        - 0.002697 * np.cos(3 * gamma) + 0.001480 * np.sin(3 * gamma)
    )
    latitude = np.deg2rad(41.9389)
    longitude = -72.6832
    solar_angle = np.deg2rad((minutes + equation_minutes + 4 * longitude) / 4 - 180)
    sun_up = np.maximum(
        np.sin(latitude) * np.sin(declination)
        + np.cos(latitude) * np.cos(declination) * np.cos(solar_angle), 0,
    )
    clear_fraction = 1 - out["cloud_cover_pct"].clip(0, 100).to_numpy() / 100
    out[SOLAR_FEATURE] = sun_up * clear_fraction
    return out


def add_range_features(base, weather, completed_load, hvn_weather=None):
    """Add inputs from weather and load available for the issue time."""
    out = base.copy()
    hours = pd.DatetimeIndex(out.index)
    temp_grid = pd.date_range(hours.min() - pd.Timedelta(hours=24), hours.max(), freq="h")
    temp = weather["temp_f"].reindex(temp_grid)
    out["temp_3h_ago_f"] = temp.shift(3).reindex(hours)
    out["temp_avg_prev24h_f"] = temp.shift(1).rolling(24).mean().reindex(hours)
    for lag in (48, 168):
        out[f"load_{lag}h_mw"] = completed_load.reindex(
            hours - pd.Timedelta(hours=lag)
        ).to_numpy()
    out["heating_degrees"] = np.maximum(65 - out["temp_f"], 0)
    out["cooling_degrees"] = np.maximum(out["temp_f"] - 65, 0)
    out["day_of_year"] = hours.tz_convert("America/New_York").dayofyear
    if hvn_weather is not None:
        out[HVN_WEATHER] = hvn_weather.reindex(hours)[HVN_WEATHER]
    return add_solar_proxy(out, hours)
