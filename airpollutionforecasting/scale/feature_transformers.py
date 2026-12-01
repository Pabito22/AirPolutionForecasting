"""Code for feature transformations."""

from abc import ABC, abstractmethod
from typing import Self

import pandas
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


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

class PushForwardTransformer(BaseFeatureTransformer):
    """Identity transformer: passes the data and the column names through unchanged."""

    def fit(self, X: pandas.DataFrame, y: pandas.Series | None = None) -> Self:
        """Remember the input column names; nothing else is learned.

        Args:
            X: Data to fit on.
            y: Ignored, present for sklearn compatibility.

        Returns:
            The fitted transformer (``self``).
        """
        self.feature_names_in_ = list(X.columns)
        return self

    def transform(self, X: pandas.DataFrame) -> pandas.DataFrame:
        """Return a copy of ``X`` with no changes."""
        check_is_fitted(self, "feature_names_in_")
        return X.copy()

    def get_feature_names_out(
        self, input_features: list[str] | None = None
    ) -> list[str]:
        """Output names are identical to the input names.

        Args:
            input_features: Input column names. If ``None``, use the names
                seen during ``fit``.

        Returns:
            The input column names, unchanged.
        """
        check_is_fitted(self, "feature_names_in_")
        if input_features is None:
            return list(self.feature_names_in_)
        if list(input_features) != self.feature_names_in_:
            raise ValueError(
                "input_features do not match the column names seen during fit."
            )
        return list(input_features)