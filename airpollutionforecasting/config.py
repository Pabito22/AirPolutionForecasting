"""Configuration file for PM10 forecasting project."""

import hashlib
from pathlib import Path
import yaml

from dotenv import load_dotenv
from loguru import logger
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from airpollutionforecasting.utils import scaled_col_name


# Load environment variables from .env file if it exists
load_dotenv()

# Paths
PROJ_ROOT = Path(__file__).resolve().parents[1]
logger.info(f"PROJ_ROOT path is: {PROJ_ROOT}")

DATA_DIR = PROJ_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"

MODELS_DIR = PROJ_ROOT / "models"

REPORTS_DIR = PROJ_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Load the YAML configuration
CONFIG_PATH = PROJ_ROOT / "config" / "base.yaml"

# Place to keep the logs of configurations used
LOGS_DIR = PROJ_ROOT / "logs"


@dataclass
class SavedConfigMixin:
    """Adds hash-based persistence to a configuration dataclass.

    After ``register_config`` is called, the configuration section is stored in
    ``<logs_dir>/<section>/<hash>.yaml`` and the hash and path are kept on the
    instance, so downstream steps can name their output files after them.

    Attributes:
        config_hash (str | None): Short SHA-256 hash of the canonical section.
        config_path (Path | None): Location of the saved configuration file.
    """

    # kw_only lets subclasses keep their own non-default fields (e.g. DatasetConfig).
    config_hash: str | None = field(default=None, kw_only=True, compare=False)
    config_path: Path | None = field(default=None, kw_only=True, compare=False)

    def register_config(
        self,
        section_name: str,
        raw_section: dict[str, Any],
        logs_dir: Path = LOGS_DIR,
        hash_length: int = 12,
    ) -> None:
        """Hash the configuration section and save it under logs_dir/section_name.

        Args:
            section_name (str): Name of the YAML section, e.g. "feature".
            raw_section (dict[str, Any]): The section exactly as read from YAML.
            logs_dir (Path): Root directory for saved configurations.
            hash_length (int): Number of hex characters of the hash to keep.
        """
        canonical = yaml.safe_dump(
            raw_section, sort_keys=True, default_flow_style=False
        )
        self.config_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[
            :hash_length
        ]

        path = logs_dir / section_name / f"{self.config_hash}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():  # same config -> same file, nothing to rewrite
            path.write_text(canonical, encoding="utf-8")
        self.config_path = path


@dataclass
class DatasetConfig(SavedConfigMixin):
    """Dataset configuration.

    Attributes:
        min_date (datetime): Minimum date that is expected to exist and to be taken from the dataset.
        max_date (datetime): Maximum date that is expected to exist and to be taken from the dataset.
        path (str): Path to the dataset file.
        column_mapping(dict[str,str]): Mapping of column names from the dataset to the ones provided in
        configuraion.
        column_types (dict[str, str]): Mapping of column name to its type.
        data_split_dates (list[datetime]): List of dates, that specify the start and end of train, validation
            and test datasets: [train_start, train_end, val_start, val_end, test_start, test_end]
        numeric_cols (list[str]): A list of numerical columns used in the oryginal dataset.
    """

    min_date: datetime
    max_date: datetime
    path: str
    column_mapping: dict[str, str]
    column_types: dict[str, str]
    data_split_dates: list[datetime]
    numeric_cols: list["str"]

    @classmethod
    def load_config(cls, config_path: Path = CONFIG_PATH) -> "DatasetConfig":
        """Create a dataset configuration from the YAML file."""
        with config_path.open("r", encoding="utf-8") as conf_file:
            yaml_config: dict[str, Any] = yaml.safe_load(conf_file)

        try:
            dataset_config = yaml_config["dataset"]
            instance = cls(
                min_date=datetime.fromisoformat(dataset_config["min_date"]),
                max_date=datetime.fromisoformat(dataset_config["max_date"]),
                path=dataset_config["path"],
                column_mapping=dataset_config["column_mapping"],
                column_types=dataset_config["column_types"],
                data_split_dates=[
                    datetime.fromisoformat(val)
                    for val in dataset_config["data_split_dates"]
                ],
                numeric_cols=[
                    k for k in dataset_config["column_types"].keys() if k != "time"
                ],
            )
            instance.register_config("dataset", dataset_config)
            return instance
        except (KeyError, TypeError) as error:
            raise ValueError(
                "Invalid or incomplete dataset configuration in YAML."
            ) from error


@dataclass
class FeatureConfig(SavedConfigMixin):
    """Configuration of the features used for modelling.

    Each attribute corresponds to one type of feature creator. An empty
    attribute means that feature type is not used.

    Attributes:
        keep_cols (list[str]): Columns that already exist in the loaded data and
            are passed unchanged to the next steps of the pipeline. Any column not
            listed here is dropped from modelling, unless it is used by another
            feature type. Only columns present in
            ``DatasetConfig.column_mapping.values()`` are accepted.
        cos_sin_cols (dict[str, float]): Periodic columns to be encoded as a
            sine and cosine pair, mapped to their period (denominator), e.g.
            ``{"hour": 24, "weekday": 7}``. For each column ``x`` with
            denominator ``T`` two features are created:

                sin_x = sin(2 * pi * x / T)
                cos_x = cos(2 * pi * x / T)

            The new feature names are the column name prefixed with ``sin_`` or
            ``cos_``. Only columns present in
            ``DatasetConfig.column_mapping.values()`` are accepted.

    Example:
        >>> FeatureConfig(keep_cols=["pm10"], cos_sin_cols={"hour": 24})
    """

    keep_cols: list[str] = field(default_factory=list)
    cos_sin_cols: dict[str, float] = field(default_factory=dict)

    @property
    def output_cols(self) -> list[str]:
        """Columns present in the file created by the feature creation step.

        Includes ``keep_cols`` and the generated ``sin_``/``cos_`` columns.
        """
        return [
            *self.keep_cols,
            *(f"{p}_{c}" for c in self.cos_sin_cols for p in ("sin", "cos")),
        ]

    @classmethod
    def load_config(cls, config_path: Path = CONFIG_PATH) -> "FeatureConfig":
        with config_path.open("r", encoding="utf-8") as conf_file:
            yaml_config: dict[str, Any] = yaml.safe_load(conf_file)
        try:
            feature_config = yaml_config["feature"] or {}
            allowed_cols = set(yaml_config["dataset"]["column_mapping"].values())
        except (KeyError, TypeError, AttributeError) as error:
            raise ValueError(
                "Invalid or incomplete feature configuration in YAML."
            ) from error

        keep_cols = feature_config.get("keep_cols", [])
        cos_sin_cols = feature_config.get("cos_sin_cols", {})

        invalid_cols = [c for c in (*keep_cols, *cos_sin_cols) if c not in allowed_cols]
        if invalid_cols:
            raise ValueError(
                f"Columns {invalid_cols} not present in dataset.column_mapping values!"
            )

        instance = cls(keep_cols=keep_cols, cos_sin_cols=cos_sin_cols)
        instance.register_config("feature", feature_config)
        return instance


@dataclass
class TransformerConfig:
    """One transformation step.

    Attributes:
        name (str): Name of the step, e.g. "standard".
        params (dict[str, Any]): Keyword arguments for the step's constructor,
            e.g. {"with_mean": False}.

    Example:
        >>> TransformerConfig(name="standard", params={"with_mean": False})
    """

    name: str
    params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load_config(
        cls, name: str, params: dict[str, Any] | None
    ) -> "TransformerConfig":
        """Load one step; an empty YAML value (None) means no params."""
        return cls(name=name, params=dict(params or {}))


@dataclass
class TransConfigPipe:
    """One feature transformation pipeline.

    Attributes:
        name (str): Pipeline name, appended to the column names after processing.
        cols (list[str]): Columns transformed by this pipeline.
        steps (list[TransformerConfig]): Steps in the order given in the YAML.

    YAML:
        pipe_name1:
          cols: [time, pm_10]
          transformations:
            standard:
              with_mean: false
    """

    name: str
    cols: list[str]
    steps: list[TransformerConfig]

    @classmethod
    def load_config(cls, name: str, pipe_config: dict[str, Any]) -> "TransConfigPipe":
        """Load the configuration of one pipeline."""
        steps = [
            TransformerConfig.load_config(step_name, params)
            for step_name, params in pipe_config["transformations"].items()
        ]
        return cls(name=name, cols=list(pipe_config["cols"]), steps=steps)


@dataclass
class TransConfigPipes(SavedConfigMixin):
    """All feature transformation pipelines used in the project.

    Attributes:
        pipelines (list[TransConfigPipe]): Pipelines in YAML order. Names must be
            unique, because they are appended to the column names.
    """

    pipelines: list[TransConfigPipe]

    @property
    def output_cols(self) -> list[str]:
        """Column names produced by all pipelines (col + pipeline name), no duplicates."""
        cols_out: list[str] = []
        for pipe in self.pipelines:
            for col in pipe.cols:
                name = scaled_col_name(col, pipe.name)
                if name not in cols_out:
                    cols_out.append(name)
        return cols_out

    @classmethod
    def load_config(cls, config_path: Path = CONFIG_PATH) -> "TransConfigPipes":
        """Load the feature transformation pipelines configuration."""
        with config_path.open("r", encoding="utf-8") as conf_file:
            yaml_config: dict[str, Any] = yaml.safe_load(conf_file)
        try:
            raw = yaml_config["transformation_pipelines"] or {}
        except (KeyError, TypeError) as error:
            raise ValueError(
                "Invalid or incomplete transformation configuration in YAML."
            ) from error

        pipelines = [
            TransConfigPipe.load_config(name, pipe_config)
            for name, pipe_config in raw.items()
        ]
        instance = cls(pipelines=pipelines)
        instance.register_config("transformation_pipelines", raw)
        return instance


@dataclass
class ModelConfig(SavedConfigMixin):
    """Configuration of the forecasting model.

    Attributes:
        name (str): Key of the model in ``DEFINED_MODELS``, e.g. "sarimax".
        max_history (int): Maximum number of past time steps the evaluator
            hands to the model for one prediction.
        pred_horizon (int): Number of future time steps the model predicts.
        target_col (str): Name of the column to predict.
        time_col (str): Name of the column holding timestamps.
        params (dict[str, Any]): Model-specific keyword options,
            e.g. {"order": [1, 0, 1]}.

    YAML:
        model:
          name: sarimax
          max_history: 500
          pred_horizon: 24
          target_col: pm_10_pipe_name1
          time_col: time_raw
          params:
            order: [1, 0, 1]
            seasonal_order: [1, 0, 1, 24]
            exog_cols: [temperature_weather_pipe]
    """

    name: str
    max_history: int
    pred_horizon: int
    target_col: str
    time_col: str
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate window sizes and column names."""
        for attr in ("max_history", "pred_horizon"):
            value = getattr(self, attr)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(
                    f"`model.{attr}` must be a positive integer, got {value!r}."
                )
        for attr in ("target_col", "time_col"):
            value = getattr(self, attr)
            if not isinstance(value, str) or not value:
                raise ValueError(
                    f"`model.{attr}` must be a non-empty string, got {value!r}."
                )

    @classmethod
    def load_config(cls, config_path: Path = CONFIG_PATH) -> "ModelConfig":
        """Load the model configuration from the YAML file."""
        with config_path.open("r", encoding="utf-8") as conf_file:
            yaml_config: dict[str, Any] = yaml.safe_load(conf_file)
        try:
            raw = yaml_config["model"]
            instance = cls(
                name=raw["name"],
                max_history=raw["max_history"],
                pred_horizon=raw["pred_horizon"],
                target_col=raw["target_col"],
                time_col=raw["time_col"],
                params=dict(raw.get("params") or {}),
            )
        except (KeyError, TypeError, AttributeError) as error:
            raise ValueError(
                "Invalid or incomplete model configuration in YAML (expected "
                "`model: {name, max_history, pred_horizon, target_col, time_col, params: {...}}`)."
            ) from error
        instance.register_config("model", raw)
        return instance

@dataclass
class RaportConfig(SavedConfigMixin):
    """Raport generating configuration.
    
    target_unit(str): Unit of the target, used for plotting purposes.
    pred_name(str): How to display target name on plots and analysis.
    truth_name(str): How to display the ground truth of the target on plots and in reports.
    with_test (bool): Whether to evaluate the test data as well or not. Test split
    should be used only once at the end.
    nr_of_plots_per_split(int): How many plots per each split should appear in the report.
    """
    target_unit:str = r'\mu g / m^3'
    pred_name: str = r'\hat{PM10}'
    truth_name: str = r'PM10'
    with_test: bool = False
    nr_of_plots_per_split: int = 10

    @classmethod
    def load_config(cls, config_path: Path = CONFIG_PATH) -> "ModelConfig":
        """Load report configuration from the YAML file."""
        with config_path.open("r", encoding="utf-8") as conf_file:
            yaml_config: dict[str, Any] = yaml.safe_load(conf_file)
        try:
            raw = yaml_config["raport"]
            instance = cls(
                target_unit=raw["target_unit"] if raw["target_unit"] is not None else cls.target_unit ,
                pred_name=raw["pred_name"] if raw["pred_name"] is not None else cls.pred_name ,
                truth_name=raw["truth_name"] if raw["truth_name"] is not None else cls.truth_name ,
                with_test=raw["with_test"] if raw["with_test"] is not None else cls.with_test ,
                nr_of_plots_per_split=raw["with_test"] if raw["with_test"] is not None else cls.with_test ,
            )
        except (KeyError, TypeError, AttributeError) as error:
            raise ValueError(
                "Invalid or incomplete model configuration in YAML (expected "
                "`model: {name, max_history, pred_horizon, target_col, time_col, params: {...}}`)."
            ) from error
        instance.register_config("raport", raw)
        return instance



