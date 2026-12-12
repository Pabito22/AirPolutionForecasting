"""Base class for all forecasting models."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Self

import pandas

from airpollutionforecasting.config import (
    PROJ_ROOT,
    DatasetConfig,
    FeatureConfig,
    ModelConfig,
    TransConfigPipes,
)

MODELS_DIR = PROJ_ROOT / "models"


class BaseModel(ABC):
    """Common interface for all forecasting models."""

    def __init__(
        self,
        model_config: ModelConfig,
        transformation_config: TransConfigPipes,
        feature_config: FeatureConfig,
        data_config: DatasetConfig,
    ):
        """Store the configurations and the values every model needs."""
        self.model_config = model_config
        self.transformation_config = transformation_config
        self.feature_config = feature_config
        self.data_config = data_config

        self.horizon: int = model_config.pred_horizon  # steps to predict
        self.max_history: int = model_config.max_history
        self.target: str = model_config.target_col  # e.g. "pm_10"
        self.time_col: str = model_config.time_col

    @abstractmethod
    def fit(self, train: pandas.DataFrame, val: pandas.DataFrame | None = None) -> Self:
        """Train on time-indexed data. ``val`` is optional (SARIMAX can ignore it)."""

    @abstractmethod
    def predict(
        self, history: pandas.DataFrame, future_exog: pandas.DataFrame | None = None
    ) -> pandas.DataFrame:
        """Return ``horizon`` predictions after the end of ``history``.

        Output: DataFrame indexed by future timestamps, one column (the target).
        """

    @abstractmethod
    def save(self, path: Path | None = None) -> Path: ...

    """Save the model."""

    @classmethod
    @abstractmethod
    def load(
        cls, model_config, transformation_config, feature_config, data_config
    ) -> Self: ...

    """Load the model."""

    @property
    def path(self) -> Path:
        """Unique file path of this model, derived from all configurations.

        Format:
        <name>_<model_hash>_scale_<scale_hash>_feature_<feature_hash>_data_<data_hash>.joblib
        """
        # ensure that the config was hashed before
        hashes = {
            "model": self.model_config.config_hash,
            "scale": self.transformation_config.config_hash,
            "feature": self.feature_config.config_hash,
            "data": self.data_config.config_hash,
        }
        missing = [k for k, v in hashes.items() if v is None]
        if missing:
            raise ValueError(f"Config(s) without a hash (not registered): {missing}")

        name = (
            f"{self.model_config.name}_{self.model_config.config_hash}"
            f"_scale_{self.transformation_config.config_hash}"
            f"_feature_{self.feature_config.config_hash}"
            f"_data_{self.data_config.config_hash}.joblib"
        )
        return MODELS_DIR / name

    def is_trained(self) -> bool:
        """True if a model with exactly these configurations was already saved."""
        return self.path.exists()
