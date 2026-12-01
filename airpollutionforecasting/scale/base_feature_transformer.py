"""Code for feature transformations."""

from abc import ABC, abstractmethod
from typing import Self

import pandas
from sklearn.base import BaseEstimator, TransformerMixin


class BaseFeatureTransformer(TransformerMixin, BaseEstimator, ABC):
    """Base class for feature transformers.

    Every child must implement ``fit``, ``transform`` and
    ``get_feature_names_out``, including transformers that do not rename columns.
    """

    @abstractmethod
    def fit(self, X: pandas.DataFrame, y: pandas.Series | None = None) -> Self:
        """Learn the parameters of the transformation from ``X``.

        Args:
            X: Data to fit the transformer on (training data only).
            y: Ignored, present for sklearn compatibility.

        Returns:
            The fitted transformer (``self``).
        """

    @abstractmethod
    def transform(self, X: pandas.DataFrame) -> pandas.DataFrame:
        """Apply the learned transformation to ``X``."""

    @abstractmethod
    def get_feature_names_out(
        self, input_features: list[str] | None = None
    ) -> list[str]:
        """Names of the columns produced by ``transform``.

        Args:
            input_features: Input column names. If ``None``, use
                ``feature_names_in_`` learned during ``fit``.

        Returns:
            Output column names, in the order they appear in ``transform``.
        """