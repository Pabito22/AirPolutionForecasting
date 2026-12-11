"""Base model factory"""


from abc import ABC, abstractmethod
from pathlib import Path
from typing import Self
import pandas

class BaseModel(ABC):
    """Common interface for all forecasting models."""

    def __init__(self, horizon: int, target: str, **params):
        """initialise model."""
        self.horizon = horizon      # steps to predict
        self.target = target        # e.g. "pm_10"

    @abstractmethod
    def fit(self, train: pandas.DataFrame, val: pandas.DataFrame | None = None) -> Self:
        """Train on time-indexed data. ``val`` is optional (SARIMAX can ignore it)."""

    @abstractmethod
    def predict(self, history: pandas.DataFrame,
                future_exog: pandas.DataFrame | None = None) -> pandas.DataFrame:
        """Return ``horizon`` predictions after the end of ``history``.

        Output: DataFrame indexed by future timestamps, one column (the target).
        """

    @abstractmethod
    def save(self, path: Path) -> Path: ...
    """Save the model."""

    @classmethod
    @abstractmethod
    def load(cls, path: Path) -> Self: ...
    """Load the model."""