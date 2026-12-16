"""Class that evaluates results of various models."""

from collections import defaultdict
from typing import Callable

import pandas

from airpollutionforecasting.config import (
    DatasetConfig,
    FeatureConfig,
    ModelConfig,
    TransConfigPipes,
)
from airpollutionforecasting.evaluation.error_metrics import (
    mae, mape, mse, r2, rmse, srmse,
)
from airpollutionforecasting.models.model_factory import create_model


class ModelEvaluator:
    """Class that evaluates results of various models."""

    _error_metrics: tuple[Callable, ...] = (mse, rmse, mae, mape, r2, srmse)

    def __init__(
        self,
        model_config: ModelConfig,
        transformation_config: TransConfigPipes,
        feature_config: FeatureConfig,
        data_config: DatasetConfig,
    ):
        """Initialize class."""
        self.model_config = model_config
        self.transformation_config = transformation_config
        self.feature_config = feature_config
        self.data_config = data_config

    def evaluate(
        self,
        scaled_data: pandas.DataFrame,
        split: str | None = None,
        stride: int | None = None,
    ) -> pandas.DataFrame:
        """Evaluate a trained model on rolling windows and aggregate the metrics.

        Args:
            scaled_data: Scaled data on which the evaluation is made.
            split: Name of the data split being evaluated (e.g. "val", "test").
                Currently only informational.
            stride: Step between consecutive windows. Defaults to the
                model's max_history (non-overlapping input windows).

        Returns:
            DataFrame with one row per aggregation (mean, median, var) and one
            column per error metric.

        Raises:
            ValueError: If the model with this configuration was not trained before.

        Notes:
            The model must have been trained before it can be evaluated.
        """
        model = create_model(
            model_config=self.model_config,
            transformation_config=self.transformation_config,
            feature_config=self.feature_config,
            data_config=self.data_config,
        )
        if not model.is_trained():
            raise ValueError("Model with this configuration was not trained before!")
        model = type(model).load(
            self.model_config,
            self.transformation_config,
            self.feature_config,
            self.data_config,
        )

        input_length = self.model_config.max_history
        output_length = self.model_config.pred_horizon
        target_col = self.model_config.target_col
        date_col = self.model_config.time_col
        stride = stride or input_length

        data = scaled_data.copy()
        data[date_col] = pandas.to_datetime(data[date_col])
        y_true = data[target_col]

        scores: dict[str, list[float]] = defaultdict(list)
        start = 0
        while start + input_length + output_length <= len(data):
            model_input = data.iloc[start : start + input_length]
            prediction = model.predict(history=model_input)
            target = y_true.iloc[
                start + input_length : start + input_length + output_length
            ]
            for metric in self._error_metrics:
                scores[metric.__name__].append(metric(target, prediction))
            start += stride

        if not scores:
            raise ValueError("Not enough data for even a single evaluation window.")

        results = pandas.DataFrame(scores)
        return results.agg(["mean", "median", "var"])