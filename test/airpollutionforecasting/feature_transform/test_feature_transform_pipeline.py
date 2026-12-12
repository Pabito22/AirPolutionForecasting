"""Tests for FeatureTransformPipeline: create, apply, naming and error handling."""

from datetime import datetime
from pathlib import Path

import joblib
import numpy
import pandas
import pytest

from airpollutionforecasting.config import (
    DatasetConfig,
    FeatureConfig,
    TransConfigPipe,
    TransConfigPipes,
    TransformerConfig,
)
from airpollutionforecasting.feature_transform import feature_transform_pipeline
from airpollutionforecasting.feature_transform.feature_transform_pipeline import (
    FeatureTransformPipeline,
)
from airpollutionforecasting.utils import scaled_col_name

# Fake hashes, so the expected file names are easy to write down.
SCALE_HASH, FEATURE_HASH, DATA_HASH = "h1", "h2", "h3"
HASHES = f"scale_{SCALE_HASH}_feature_{FEATURE_HASH}_data_{DATA_HASH}"

FEATURE_COLS = [
    "time",
    "pm_10",
    "temperature",
    "sin_wind_direction",
    "cos_wind_direction",
]


# --------------------------------------------------------------------- helpers


def make_data(
    n: int = 100, seed: int = 0, pm_shift: float = 0.0, start: str = "2024-01-01"
) -> pandas.DataFrame:
    """Feature data with exactly the columns of ``FeatureConfig.output_cols``."""
    rng = numpy.random.default_rng(seed)
    angle = rng.uniform(0, 2 * numpy.pi, n)
    return pandas.DataFrame(
        {
            "time": pandas.date_range(start, periods=n, freq="h"),
            "pm_10": rng.normal(50, 20, n) + pm_shift,
            "temperature": rng.normal(10, 5, n),
            "sin_wind_direction": numpy.sin(angle),
            "cos_wind_direction": numpy.cos(angle),
        }
    )


def default_pipes() -> list[TransConfigPipe]:
    return [
        TransConfigPipe("raw", ["time"], [TransformerConfig("push_forward")]),
        TransConfigPipe("pipe_name1", ["pm_10"], [TransformerConfig("standard")]),
        TransConfigPipe(
            "weather_pipe", ["temperature"], [TransformerConfig("standard")]
        ),
        TransConfigPipe(
            "angle",
            ["sin_wind_direction", "cos_wind_direction"],
            [TransformerConfig("push_forward")],
        ),
    ]


def make_pipeline(
    pipes: list[TransConfigPipe] | None = None,
) -> FeatureTransformPipeline:
    data_config = DatasetConfig(
        min_date=datetime(2024, 1, 1),
        max_date=datetime(2024, 1, 5),
        path="unused.csv",
        column_mapping={"Time": "time", "PM10": "pm_10", "Temp": "temperature"},
        column_types={"time": "datetime", "pm_10": "float", "temperature": "float"},
        data_split_dates=[datetime(2024, 1, 1)] * 6,
        numeric_cols=["pm_10", "temperature"],
        config_hash=DATA_HASH,
    )
    feature_config = FeatureConfig(
        keep_cols=["time", "pm_10", "temperature"],
        cos_sin_cols={"wind_direction": 360},
        config_hash=FEATURE_HASH,
    )
    transformation_config = TransConfigPipes(
        pipelines=default_pipes() if pipes is None else pipes,
        config_hash=SCALE_HASH,
    )
    return FeatureTransformPipeline(data_config, feature_config, transformation_config)


def read_scaled(path: Path) -> pandas.DataFrame:
    return pandas.read_csv(path, index_col=0)


# -------------------------------------------------------------------- fixtures


@pytest.fixture(autouse=True)
def tmp_proj_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Write all output into a temporary folder instead of the real data/ folder."""
    monkeypatch.setattr(feature_transform_pipeline, "PROJ_ROOT", tmp_path)
    return tmp_path


@pytest.fixture
def train() -> pandas.DataFrame:
    return make_data(seed=0)


# ---------------------------------------------------------------------- create


def test_create_returns_data_and_scaler_paths(
    train: pandas.DataFrame, tmp_proj_root: Path
) -> None:
    pipeline = make_pipeline()
    paths = pipeline.create(train, "train")

    # [data, one scaler file per pipe], scalers in the order of the pipes.
    assert len(paths) == 1 + len(default_pipes())
    assert all(p.exists() for p in paths)

    data_path, *scaler_paths = paths
    assert data_path.parent == tmp_proj_root / "data" / "feature_scaled" / "scaled_data"
    assert data_path.name == f"train_{HASHES}.csv"

    scaler_dir = tmp_proj_root / "data" / "feature_scaled" / "fitted_scalers"
    expected = [f"train_{p.name}_{HASHES}.joblib" for p in default_pipes()]
    assert [p.name for p in scaler_paths] == expected
    assert all(p.parent == scaler_dir for p in scaler_paths)


def test_create_leaves_no_temp_files(
    train: pandas.DataFrame, tmp_proj_root: Path
) -> None:
    make_pipeline().create(train, "train")
    assert not list(tmp_proj_root.rglob("*.tmp"))


def test_create_output_column_names(train: pandas.DataFrame) -> None:
    pipeline = make_pipeline()
    data_path = pipeline.create(train, "train")[0]
    scaled = read_scaled(data_path)

    # Naming rule is "<column>_<pipe_name>".
    assert "pm_10_pipe_name1" in scaled.columns
    assert "temperature_weather_pipe" in scaled.columns
    assert "time_raw" in scaled.columns
    assert "sin_wind_direction_angle" in scaled.columns

    # The file must contain exactly what the config says it will contain.
    assert list(scaled.columns) == pipeline.transformation_config.output_cols
    assert scaled_col_name("pm_10", "pipe_name1") == "pm_10_pipe_name1"


def test_create_keeps_rows_and_index(train: pandas.DataFrame) -> None:
    scaled = read_scaled(make_pipeline().create(train, "train")[0])
    assert len(scaled) == len(train)
    assert list(scaled.index) == list(train.index)


def test_standard_step_gives_zero_mean_unit_variance(train: pandas.DataFrame) -> None:
    scaled = read_scaled(make_pipeline().create(train, "train")[0])
    column = scaled["pm_10_pipe_name1"]
    assert column.mean() == pytest.approx(0.0, abs=1e-8)
    assert column.std(ddof=0) == pytest.approx(1.0)


def test_push_forward_leaves_values_unchanged(train: pandas.DataFrame) -> None:
    scaled = read_scaled(make_pipeline().create(train, "train")[0])
    for col in ("sin_wind_direction", "cos_wind_direction"):
        numpy.testing.assert_allclose(
            scaled[scaled_col_name(col, "angle")].to_numpy(), train[col].to_numpy()
        )


def test_columns_not_in_any_pipe_are_dropped(train: pandas.DataFrame) -> None:
    pipes = [TransConfigPipe("pm", ["pm_10"], [TransformerConfig("standard")])]
    scaled = read_scaled(make_pipeline(pipes).create(train, "train")[0])
    assert list(scaled.columns) == ["pm_10_pm"]


def test_steps_are_chained(train: pandas.DataFrame, tmp_proj_root: Path) -> None:
    pipes = [
        TransConfigPipe(
            "pm",
            ["pm_10"],
            [TransformerConfig("standard"), TransformerConfig("min_max")],
        )
    ]
    paths = make_pipeline(pipes).create(train, "train")
    scaled = read_scaled(paths[0])["pm_10_pm"]

    # min_max after standard maps the standardised data onto [0, 1].
    assert scaled.min() == pytest.approx(0.0)
    assert scaled.max() == pytest.approx(1.0)

    steps = joblib.load(paths[1])
    assert list(steps) == ["standard", "min_max"]


def test_repeated_step_gets_numeric_suffix(train: pandas.DataFrame) -> None:
    pipes = [
        TransConfigPipe(
            "pm",
            ["pm_10"],
            [TransformerConfig("standard"), TransformerConfig("standard")],
        )
    ]
    paths = make_pipeline(pipes).create(train, "train")
    assert list(joblib.load(paths[1])) == ["standard", "standard_1"]


def test_step_params_are_passed_to_transformer(train: pandas.DataFrame) -> None:
    pipes = [
        TransConfigPipe(
            "pm", ["pm_10"], [TransformerConfig("standard", {"with_mean": False})]
        )
    ]
    paths = make_pipeline(pipes).create(train, "train")
    scaled = read_scaled(paths[0])["pm_10_pm"]

    # Without centring the mean is not zero, the std is still one.
    assert abs(scaled.mean()) > 1.0
    assert scaled.std(ddof=0) == pytest.approx(1.0)


def test_saved_scaler_inverts_the_transformation(train: pandas.DataFrame) -> None:
    pipeline = make_pipeline()
    paths = pipeline.create(train, "train")
    scaled = read_scaled(paths[0])

    # Scalers are saved in the order of the pipes: raw, pipe_name1, ...
    pipe_names = [p.name for p in default_pipes()]
    steps = joblib.load(paths[1 + pipe_names.index("pipe_name1")])

    # The transformer was fitted on the original name, so rename it back first.
    to_invert = scaled[["pm_10_pipe_name1"]].rename(
        columns={"pm_10_pipe_name1": "pm_10"}
    )
    restored = steps["standard"].inverse_transform(to_invert)
    numpy.testing.assert_allclose(restored["pm_10"], train["pm_10"], rtol=1e-8)


def test_create_overwrites_existing_files(train: pandas.DataFrame) -> None:
    pipeline = make_pipeline()
    first = pipeline.create(train, "train")
    second = pipeline.create(train, "train")
    assert first == second


# ----------------------------------------------------------- create: failures


def test_create_duplicate_pipe_names_raises(train: pandas.DataFrame) -> None:
    pipes = [
        TransConfigPipe("same", ["pm_10"], [TransformerConfig("standard")]),
        TransConfigPipe("same", ["temperature"], [TransformerConfig("standard")]),
    ]
    with pytest.raises(ValueError, match="unique"):
        make_pipeline(pipes).create(train, "train")


def test_create_wrong_columns_raises(train: pandas.DataFrame) -> None:
    with pytest.raises(ValueError, match="do not match"):
        make_pipeline().create(train.drop(columns=["temperature"]), "train")


def test_create_wrong_column_order_raises(train: pandas.DataFrame) -> None:
    with pytest.raises(ValueError, match="do not match"):
        make_pipeline().create(train[list(reversed(FEATURE_COLS))], "train")


def test_create_unknown_step_raises(train: pandas.DataFrame) -> None:
    pipes = [TransConfigPipe("pm", ["pm_10"], [TransformerConfig("does_not_exist")])]
    with pytest.raises(ValueError, match="not defined"):
        make_pipeline(pipes).create(train, "train")


def test_create_pipe_column_not_produced_by_features_raises(
    train: pandas.DataFrame,
) -> None:
    pipes = [TransConfigPipe("pm", ["nonexistent"], [TransformerConfig("standard")])]
    with pytest.raises(ValueError, match="not produced"):
        make_pipeline(pipes).create(train, "train")


# ----------------------------------------------------------------------- apply


def test_apply_uses_statistics_fitted_on_train(train: pandas.DataFrame) -> None:
    make_pipeline().create(train, "train")

    # A fresh pipeline object proves the transformers are loaded from disk.
    # The validation data is shifted, so refitting would hide the shift.
    val = make_data(seed=1, pm_shift=100.0, start="2024-02-01")
    paths = make_pipeline().apply(val, "val")
    assert len(paths) == 1

    scaled = read_scaled(paths[0])
    expected = (val["pm_10"] - train["pm_10"].mean()) / train["pm_10"].std(ddof=0)
    numpy.testing.assert_allclose(
        scaled["pm_10_pipe_name1"].to_numpy(), expected.to_numpy(), rtol=1e-8
    )
    # Not standardised on its own statistics: the mean is far from zero.
    assert scaled["pm_10_pipe_name1"].mean() > 3


def test_apply_output_matches_create_columns(train: pandas.DataFrame) -> None:
    pipeline = make_pipeline()
    train_scaled = read_scaled(pipeline.create(train, "train")[0])
    val_scaled = read_scaled(pipeline.apply(make_data(seed=1), "val")[0])
    assert list(val_scaled.columns) == list(train_scaled.columns)


def test_apply_file_name_uses_split(train: pandas.DataFrame) -> None:
    pipeline = make_pipeline()
    pipeline.create(train, "train")
    path = pipeline.apply(make_data(seed=1), "test")[0]
    assert path.name == f"test_{HASHES}.csv"


def test_apply_chained_steps_matches_create(train: pandas.DataFrame) -> None:
    pipes = [
        TransConfigPipe(
            "pm",
            ["pm_10"],
            [TransformerConfig("standard"), TransformerConfig("min_max")],
        )
    ]
    pipeline = make_pipeline(pipes)
    train_scaled = read_scaled(pipeline.create(train, "train")[0])

    # Applying the train transformers to the train data gives the same result.
    again = read_scaled(pipeline.apply(train, "train_again")[0])
    numpy.testing.assert_allclose(
        again["pm_10_pm"].to_numpy(), train_scaled["pm_10_pm"].to_numpy()
    )


def test_apply_without_create_raises(train: pandas.DataFrame) -> None:
    with pytest.raises(FileNotFoundError, match="create"):
        make_pipeline().apply(train, "val")


def test_apply_wrong_columns_raises(train: pandas.DataFrame) -> None:
    pipeline = make_pipeline()
    pipeline.create(train, "train")
    with pytest.raises(ValueError, match="do not match"):
        pipeline.apply(train.drop(columns=["pm_10"]), "val")


def test_apply_different_fitted_split(train: pandas.DataFrame) -> None:
    pipeline = make_pipeline()
    pipeline.create(train, "other")
    # Default fitted_split="train" has nothing saved, "other" does.
    with pytest.raises(FileNotFoundError):
        pipeline.apply(make_data(seed=1), "val")
    pipeline.apply(make_data(seed=1), "val", fitted_split="other")
