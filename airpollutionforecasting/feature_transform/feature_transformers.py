"""Code for feature transformations."""

from abc import ABC, abstractmethod
from typing import Self

import pandas
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted
from sklearn.preprocessing import StandardScaler, MinMaxScaler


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
    def fit_transform(self, X, y = None, **fit_params):
        return super().fit_transform(X, y, **fit_params)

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


class StandardFeatureTransformer(BaseFeatureTransformer):
    """Standardise columns to zero mean and unit variance.

    Thin wrapper around ``sklearn.preprocessing.StandardScaler`` that takes and
    returns DataFrames, keeping the index and column names.

    Args:
        with_mean: Centre the data before scaling.
        with_std: Scale the data to unit variance.
    """

    def __init__(self, with_mean: bool = True, with_std: bool = True):
        # Only store parameters (required by BaseEstimator.get_params / clone).
        self.with_mean = with_mean
        self.with_std = with_std

    def fit(self, X: pandas.DataFrame, y: pandas.Series | None = None) -> Self:
        """Learn mean and standard deviation of each column from ``X``.

        Args:
            X: Training data only, to avoid leakage.
            y: Ignored, present for sklearn compatibility.

        Returns:
            The fitted transformer (``self``).
        """
        self.scaler_ = StandardScaler(
            with_mean=self.with_mean, with_std=self.with_std
        ).fit(X)
        self.feature_names_in_ = list(X.columns)
        return self

    def transform(self, X: pandas.DataFrame) -> pandas.DataFrame:
        """Standardise ``X`` using the statistics learned in ``fit``."""
        self._check_columns(X)
        values = self.scaler_.transform(X[self.feature_names_in_])
        return pandas.DataFrame(values, index=X.index, columns=self.feature_names_in_)

    def inverse_transform(self, X: pandas.DataFrame) -> pandas.DataFrame:
        """Undo the scaling, e.g. to bring predictions back to original units."""
        self._check_columns(X)
        values = self.scaler_.inverse_transform(X[self.feature_names_in_])
        return pandas.DataFrame(values, index=X.index, columns=self.feature_names_in_)

    def get_feature_names_out(
        self, input_features: list[str] | None = None
    ) -> list[str]:
        """Output names are identical to the input names."""
        check_is_fitted(self, "feature_names_in_")
        if input_features is None:
            return list(self.feature_names_in_)
        if list(input_features) != self.feature_names_in_:
            raise ValueError(
                "input_features do not match the column names seen during fit."
            )
        return list(input_features)

    def _check_columns(self, X: pandas.DataFrame) -> None:
        """Ensure the transformer is fitted and ``X`` has the fitted columns."""
        check_is_fitted(self, ["scaler_", "feature_names_in_"])
        missing = [c for c in self.feature_names_in_ if c not in X.columns]
        if missing:
            raise ValueError(f"Columns missing from input data: {missing}")

class MinMaxFeatureTransformer(BaseFeatureTransformer):
    """Scale columns to a given range, by default [0, 1].

    Thin wrapper around ``sklearn.preprocessing.MinMaxScaler`` that takes and
    returns DataFrames, keeping the index and column names.

    Args:
        feature_range: Desired range ``(min, max)`` of the transformed data.
        clip: Clip transformed values of unseen data to ``feature_range``.
    """

    def __init__(
        self, feature_range: tuple[float, float] = (0.0, 1.0), clip: bool = False
    ):
        # Only store parameters (required by BaseEstimator.get_params / clone).
        self.feature_range = feature_range
        self.clip = clip

    def fit(self, X: pandas.DataFrame, y: pandas.Series | None = None) -> Self:
        """Learn the minimum and maximum of each column from ``X``.

        Args:
            X: Training data only, to avoid leakage.
            y: Ignored, present for sklearn compatibility.

        Returns:
            The fitted transformer (``self``).
        """
        self.scaler_ = MinMaxScaler(
            feature_range=self.feature_range, clip=self.clip
        ).fit(X)
        self.feature_names_in_ = list(X.columns)
        return self

    def transform(self, X: pandas.DataFrame) -> pandas.DataFrame:
        """Scale ``X`` using the min and max learned in ``fit``."""
        self._check_columns(X)
        values = self.scaler_.transform(X[self.feature_names_in_])
        return pandas.DataFrame(values, index=X.index, columns=self.feature_names_in_)

    def inverse_transform(self, X: pandas.DataFrame) -> pandas.DataFrame:
        """Undo the scaling, e.g. to bring predictions back to original units."""
        self._check_columns(X)
        values = self.scaler_.inverse_transform(X[self.feature_names_in_])
        return pandas.DataFrame(values, index=X.index, columns=self.feature_names_in_)

    def get_feature_names_out(
        self, input_features: list[str] | None = None
    ) -> list[str]:
        """Output names are identical to the input names."""
        check_is_fitted(self, "feature_names_in_")
        if input_features is None:
            return list(self.feature_names_in_)
        if list(input_features) != self.feature_names_in_:
            raise ValueError(
                "input_features do not match the column names seen during fit."
            )
        return list(input_features)

    def _check_columns(self, X: pandas.DataFrame) -> None:
        """Ensure the transformer is fitted and ``X`` has the fitted columns."""
        check_is_fitted(self, ["scaler_", "feature_names_in_"])
        missing = [c for c in self.feature_names_in_ if c not in X.columns]
        if missing:
            raise ValueError(f"Columns missing from input data: {missing}")