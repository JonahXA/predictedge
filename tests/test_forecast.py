"""The live path must forecast the extreme each series settles on.

Regression: until v3, daily-low markets were forecast from the daily high.
"""

from datetime import date

import pandas as pd

from predictedge import forecast
from predictedge.config import WEATHER_SERIES


def _fake_api(url, params, refresh=False):
    var = params["daily"]
    temp = {"temperature_2m_max": 80.0, "temperature_2m_min": 55.0}[var]
    return {"daily": {
        "time": ["2026-12-24"], f"{var}_gfs_seamless": [temp], f"{var}_ecmwf_ifs025": [temp + 1],
    }}


def test_live_members_request_the_extreme_the_series_settles_on(monkeypatch):
    monkeypatch.setattr(forecast, "get_json", _fake_api)
    high = forecast._live_members(40.8, -74.0, "America/New_York", "high")
    low = forecast._live_members(40.8, -74.0, "America/New_York", "low")
    assert high.loc[date(2026, 12, 24)].tolist() == [80.0, 81.0]
    assert low.loc[date(2026, 12, 24)].tolist() == [55.0, 56.0]
    assert list(low.columns) == ["gfs_seamless", "ecmwf_ifs025"]


def test_error_history_uses_the_same_extreme(monkeypatch):
    series = "KXLOWTNYC"
    assert WEATHER_SERIES[series]["kind"] == "low"
    monkeypatch.setattr(forecast.ingest, "load_markets", lambda: pd.DataFrame({
        "series_ticker": [series], "event_ticker": [f"{series}-26DEC20"], "expiration_value": ["54.0"],
    }))
    seen = {}

    def fake_highs(lat, lon, tz, start, end, lead_days=1, models=None, kind="high"):
        seen["kind"] = kind
        return pd.DataFrame({"a": [55.0], "b": [57.0]}, index=[date(2026, 12, 20)])

    monkeypatch.setattr(forecast.weather, "ensemble_highs", fake_highs)
    state = forecast._error_state(series, date(2026, 12, 24))
    assert seen["kind"] == "low"
    assert state.errors == [-2.0]
