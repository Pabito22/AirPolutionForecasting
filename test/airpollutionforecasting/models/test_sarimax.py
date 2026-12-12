"""Test SARIMAX model."""

from typing import Any

import numpy as np
import pandas as pd
import pytest

from airpollutionforecasting.config import ModelConfig  # adjust path
from airpollutionforecasting.models.sarimax import SarimaxModel  # adjust path

HORIZON = 24
TARGET = "pm_10_pipe_name1"
EXOG = "temperature_weather_pipe"
TIME = "time_raw"

BASE_PARAMS: dict[str, Any] = dict(
    order=[1, 0, 1],
    seasonal_order=[1, 0, 1, 24],
    exog_cols=[EXOG],
)


def make_config(
    max_history: int = 500,
    pred_horizon: int = HORIZON,
    target_col: str = TARGET,
    time_col: str = TIME,
    **param_overrides: Any,
) -> ModelConfig:
    return ModelConfig(
        name="sarimax",
        max_history=max_history,
        pred_horizon=pred_horizon,
        target_col=target_col,
        time_col=time_col,
        params={**BASE_PARAMS, **param_overrides},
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
    return SarimaxModel(make_config()).fit(df.iloc[:1500])


# --- construction from config ------------------------------------------------


def test_config_values_are_used():
    model = SarimaxModel(make_config(max_history=300, pred_horizon=12))
    assert model.horizon == 12  # adjust if the base class names it differently
    assert model.max_history == 300
    assert model.target == TARGET
    assert model.order == (1, 0, 1)  # lists from YAML become tuples
    assert model.seasonal_order == (1, 0, 1, 24)
    assert model.exog_cols == [EXOG]
    assert model.time_col == TIME


@pytest.mark.parametrize("bad", ["", None, 5])
def test_model_config_rejects_bad_column_names(bad):
    with pytest.raises(ValueError, match="non-empty string"):
        make_config(target_col=bad)
    with pytest.raises(ValueError, match="non-empty string"):
        make_config(time_col=bad)

@pytest.mark.parametrize("key", ["target", "time_col", "target_col"])
def test_column_keys_inside_params_raise(key):
    cfg = make_config()
    cfg.params[key] = "x"
    with pytest.raises(ValueError, match=key):
        SarimaxModel(cfg)


def test_unknown_param_raises():
    with pytest.raises(ValueError, match="seasonal_oder"):
        SarimaxModel(make_config(seasonal_oder=[1, 0, 1, 24]))


def test_horizon_inside_params_raises():
    # Old config format: horizon must now live at model.pred_horizon.
    with pytest.raises(ValueError, match="horizon"):
        SarimaxModel(make_config(horizon=HORIZON))


def test_construction_does_not_mutate_config():
    cfg = make_config()
    before = dict(cfg.params)
    SarimaxModel(cfg)
    assert cfg.params == before


@pytest.mark.parametrize("bad", [0, -1, 1.5, True])
def test_model_config_rejects_bad_window_sizes(bad):
    with pytest.raises(ValueError, match="positive integer"):
        make_config(max_history=bad)
    with pytest.raises(ValueError, match="positive integer"):
        make_config(pred_horizon=bad)


# --- predict / save / load ---------------------------------------------------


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
        SarimaxModel(make_config()).predict(history, future_exog=future_exog)


def test_fit_with_gap_raises(df):
    gappy = df.iloc[:1500].drop(index=[700])
    with pytest.raises(ValueError, match="regular frequency"):
        SarimaxModel(make_config()).fit(gappy)

def test_save_load_roundtrip(fitted_model, history, future_exog, tmp_path):
    pred = fitted_model.predict(history, future_exog=future_exog)
    path = fitted_model.save(tmp_path / "sarimax.joblib")
    loaded = SarimaxModel.load(path)
    assert loaded.model_config == fitted_model.model_config
    assert loaded.horizon == fitted_model.horizon
    assert loaded.max_history == fitted_model.max_history
    assert loaded.time_col == fitted_model.time_col
    pd.testing.assert_frame_equal(
        pred, loaded.predict(history, future_exog=future_exog)
    )

def test_predict_uses_only_max_history(fitted_model, history, future_exog):
    short = SarimaxModel(make_config(max_history=100))
    short.params_ = fitted_model.params_
    short.freq_ = fitted_model.freq_
    pd.testing.assert_frame_equal(
        short.predict(history, future_exog=future_exog),
        short.predict(history.iloc[-100:], future_exog=future_exog),
    )


