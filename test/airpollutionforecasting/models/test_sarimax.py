"""Test SARIMAX model."""

import numpy as np
import pandas as pd
import pytest

from airpollutionforecasting.models.sarimax import SarimaxModel  # adjust path

HORIZON = 24
TARGET = "pm_10_pipe_name1"
EXOG = "temperature_weather_pipe"
TIME = "time_raw"

PARAMS = dict(
    horizon=HORIZON,
    target=TARGET,
    order=[1, 0, 1],
    seasonal_order=[1, 0, 1, 24],
    exog_cols=[EXOG],
    time_col=TIME,
    max_history=500,
)


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 1700
    hours = np.arange(n)
    temperature = np.sin(2 * np.pi * hours / 24) + rng.normal(0, 0.1, n)
    noise = np.zeros(n)
    for t in range(1, n):
        noise[t] = 0.7 * noise[t - 1] + rng.normal(0, 0.3)
    pm10 = 0.8 * np.cos(2 * np.pi * hours / 24) - 0.5 * temperature + noise
    return pd.DataFrame(
        {
            TIME: pd.date_range("2024-01-01", periods=n, freq="h"),
            TARGET: pm10,
            EXOG: temperature,
        }
    )


@pytest.fixture(scope="module")
def history(df):
    return df.iloc[:1600]


@pytest.fixture(scope="module")
def future_exog(df):
    return df.iloc[1600 : 1600 + HORIZON][[EXOG]]


@pytest.fixture(scope="module")
def fitted_model(df) -> SarimaxModel:
    # Fitting is slow, so do it once for the whole module.
    return SarimaxModel(**PARAMS).fit(df.iloc[:1500])


def test_predict_shape_and_index(fitted_model, history, future_exog):
    pred = fitted_model.predict(history, future_exog=future_exog)
    assert pred.shape == (HORIZON, 1)
    assert list(pred.columns) == [TARGET]
    assert not pred.isna().any().any()
    assert pred.index[0] == history[TIME].iloc[-1] + pd.Timedelta(hours=1)


def test_save_load_roundtrip(fitted_model, history, future_exog, tmp_path):
    pred = fitted_model.predict(history, future_exog=future_exog)
    path = fitted_model.save(tmp_path / "sarimax.joblib")
    loaded = SarimaxModel.load(path)
    pd.testing.assert_frame_equal(
        pred, loaded.predict(history, future_exog=future_exog)
    )


def test_predict_with_datetime_index(fitted_model, history, future_exog):
    fitted_model.predict(history.set_index(TIME), future_exog=future_exog)


def test_predict_with_string_timestamps(fitted_model, history, future_exog):
    as_str = history.copy()
    as_str[TIME] = as_str[TIME].astype(str)
    fitted_model.predict(as_str, future_exog=future_exog)


def test_predict_requires_future_exog(fitted_model, history):
    with pytest.raises(ValueError, match="future_exog is required"):
        fitted_model.predict(history)


def test_predict_wrong_future_exog_length(fitted_model, history, future_exog):
    with pytest.raises(ValueError, match="rows"):
        fitted_model.predict(history, future_exog=future_exog.iloc[:5])


def test_predict_before_fit_raises(history, future_exog):
    with pytest.raises(RuntimeError, match="not fitted"):
        SarimaxModel(**PARAMS).predict(history, future_exog=future_exog)


def test_fit_with_gap_raises(df):
    gappy = df.iloc[:1500].drop(index=[700])
    with pytest.raises(ValueError, match="regular frequency"):
        SarimaxModel(**PARAMS).fit(gappy)
