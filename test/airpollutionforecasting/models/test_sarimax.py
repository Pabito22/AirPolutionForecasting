"""Test SARIMAX model."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest


import tempfile
from dataclasses import asdict
from pathlib import Path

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


TEST_LOGS_DIR = Path(tempfile.mkdtemp(prefix="test_model_cfg_"))


def make_config(
    max_history: int = 500,
    pred_horizon: int = HORIZON,
    target_col: str = TARGET,
    time_col: str = TIME,
    **param_overrides: Any,
) -> ModelConfig:
    """Build a registered ModelConfig; extra kwargs override/extend ``params``."""
    cfg = ModelConfig(
        name="sarimax",
        max_history=max_history,
        pred_horizon=pred_horizon,
        target_col=target_col,
        time_col=time_col,
        params={**BASE_PARAMS, **param_overrides},
    )
    raw = asdict(cfg)
    raw.pop("config_hash")  # bookkeeping fields are not part of the YAML section
    raw.pop("config_path")  # (and a Path can't go through yaml.safe_dump)
    cfg.register_config("model", raw, logs_dir=TEST_LOGS_DIR)
    return cfg


def make_configs(model_config: ModelConfig | None = None) -> tuple:
    """The four configs in constructor order.

    The other three are stubs: the model only reads ``config_hash`` from them.
    Replace with real configs if you have cheap ways to build them.
    """
    return (
        model_config or make_config(),
        SimpleNamespace(config_hash="trans"),
        SimpleNamespace(config_hash="feature"),
        SimpleNamespace(config_hash="data"),
    )


@pytest.fixture(autouse=True)
def models_dir(tmp_path, monkeypatch):
    """Never write into the real models/ folder."""
    monkeypatch.setattr(
        "airpollutionforecasting.models.base_model.MODELS_DIR", tmp_path
    )
    return tmp_path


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
    return SarimaxModel(*make_configs()).fit(df.iloc[:1500])


# --- construction from config ------------------------------------------------


def test_config_values_are_used():
    model = SarimaxModel(*make_configs(make_config(max_history=300, pred_horizon=12)))
    assert model.horizon == 12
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
        SarimaxModel(*make_configs(cfg))


def test_unknown_param_raises():
    with pytest.raises(ValueError, match="seasonal_oder"):
        SarimaxModel(*make_configs(make_config(seasonal_oder=[1, 0, 1, 24])))


def test_horizon_inside_params_raises():
    # Old config format: horizon must now live at model.pred_horizon.
    with pytest.raises(ValueError, match="horizon"):
        SarimaxModel(*make_configs(make_config(horizon=HORIZON)))


def test_construction_does_not_mutate_config():
    cfg = make_config()
    before = dict(cfg.params)
    SarimaxModel(*make_configs(cfg))
    assert cfg.params == before


@pytest.mark.parametrize("bad", [0, -1, 1.5, True])
def test_model_config_rejects_bad_window_sizes(bad):
    with pytest.raises(ValueError, match="positive integer"):
        make_config(max_history=bad)
    with pytest.raises(ValueError, match="positive integer"):
        make_config(pred_horizon=bad)


# --- path / is_trained -------------------------------------------------------


def test_path_is_deterministic_and_config_sensitive():
    a = SarimaxModel(*make_configs())
    b = SarimaxModel(*make_configs())
    assert a.path == b.path
    # needs ModelConfig.config_hash to depend on the fields (see note below)
    c = SarimaxModel(*make_configs(make_config(order=[2, 0, 1])))
    assert a.path != c.path


def test_is_trained_false_before_save_true_after(fitted_model):
    fresh = SarimaxModel(*make_configs())
    assert not fresh.is_trained()
    fitted_model.save()
    assert fitted_model.is_trained()


# --- predict / save / load ---------------------------------------------------


def test_predict_shape_and_index(fitted_model, history, future_exog):
    pred = fitted_model.predict(history, future_exog=future_exog)
    assert pred.shape == (HORIZON, 1)
    assert list(pred.columns) == [TARGET]
    assert not pred.isna().any().any()
    assert pred.index[0] == history[TIME].iloc[-1] + pd.Timedelta(hours=1)


def test_save_load_roundtrip(fitted_model, history, future_exog):
    pred = fitted_model.predict(history, future_exog=future_exog)
    path = fitted_model.save()
    assert path == fitted_model.path
    loaded = SarimaxModel.load(*make_configs())
    assert loaded.model_config == fitted_model.model_config
    assert loaded.horizon == fitted_model.horizon
    assert loaded.max_history == fitted_model.max_history
    assert loaded.time_col == fitted_model.time_col
    pd.testing.assert_frame_equal(
        pred, loaded.predict(history, future_exog=future_exog)
    )


def test_save_to_custom_path(fitted_model, tmp_path):
    path = fitted_model.save(tmp_path / "custom" / "sarimax.joblib")
    assert path.exists()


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
        SarimaxModel(*make_configs()).predict(history, future_exog=future_exog)


def test_fit_with_gap_raises(df):
    gappy = df.iloc[:1500].drop(index=[700])
    with pytest.raises(ValueError, match="regular frequency"):
        SarimaxModel(*make_configs()).fit(gappy)


def test_predict_uses_only_max_history(fitted_model, history, future_exog):
    short = SarimaxModel(*make_configs(make_config(max_history=100)))
    short.params_ = fitted_model.params_
    short.freq_ = fitted_model.freq_
    pd.testing.assert_frame_equal(
        short.predict(history, future_exog=future_exog),
        short.predict(history.iloc[-100:], future_exog=future_exog),
    )


def test_path_requires_registered_configs():
    cfg = ModelConfig(
        name="sarimax", max_history=5, pred_horizon=2, target_col=TARGET, time_col=TIME
    )
    with pytest.raises(ValueError, match="without a hash"):
        _ = SarimaxModel(*make_configs(cfg)).path
