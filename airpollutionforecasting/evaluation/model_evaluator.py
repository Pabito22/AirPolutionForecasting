"""Class that evaluates results of various models."""

from collections import defaultdict
from typing import Callable
from loguru import logger
from pathlib import Path

import pandas

from airpollutionforecasting.config import (
    REPORTS_DIR,
    DatasetConfig,
    FeatureConfig,
    ModelConfig,
    TransConfigPipes,
)
from airpollutionforecasting.evaluation.error_metrics import (
    mae,
    mape,
    mse,
    r2,
    rmse,
    srmse,
)

from airpollutionforecasting.models.model_factory import create_model

EVALUATION_DIR = REPORTS_DIR / "evaluation"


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
        stride: int = 1,
    ) -> pandas.DataFrame:
        """Evaluate a trained model on rolling windows and save all metrics.

        Args:
            scaled_data: Scaled data on which the evaluation is made.
            split: Name of the data split being evaluated (e.g. "val", "test").
                Used as a prefix of the results file name.
            stride: Step between consecutive windows. Defaults to 1
                (the window moves one time step at a time).

        Returns:
            DataFrame with one row per evaluation window. The same data is
            saved to ``self.path(split)``. Columns:

            - one column per error metric (named after the metric function,
              e.g. ``mse``, ``rmse``), holding the score of that window,
            - ``date``: the timestamp of the last row of the window's model
              input, i.e. the moment the forecast was made. The forecast
              (and the scored target) covers the ``pred_horizon`` time steps
              right after this date.
            - ``target_mean``: the mean of the true target values in the
              forecast window (the ``pred_horizon`` steps after ``date``),
              in scaled units. It is only a descriptor of the window, not a
              metric, and is ignored by ``aggregate``.

        Raises:
            ValueError: If the model with this configuration was not trained before,
                or if there is not enough data for a single window.

        Notes:
            The model must have been trained before it can be evaluated.
            Use ``aggregate`` on the saved file to get mean, median and variance.
        """
        logger.info(f"Evaluating model {self.model_config.name}..")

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

        data = scaled_data.copy()
        data[date_col] = pandas.to_datetime(data[date_col])
        y_true = data[target_col]
        #TODO: Ensure that u r using right SRMSSE!
        scores: dict[str, list] = defaultdict(list)
        start = 0
        while start + input_length + output_length <= len(data):
            model_input = data.iloc[start : start + input_length]
            # save the date right before prediction was made for later purposes
            prediction_date = model_input[date_col].iloc[-1]
            prediction = model.predict(history=model_input)
            target = y_true.iloc[
                start + input_length : start + input_length + output_length
            ]
            for metric in self._error_metrics:
                scores[metric.__name__].append(metric(target, prediction))
            scores["date"].append(prediction_date)
            scores["target_mean"].append(target.mean())  # mean true value in the forecast window
            start += stride

        if not scores:
            raise ValueError("Not enough data for even a single evaluation window.")

        results = pandas.DataFrame(scores)

        path = self.path(split)
        path.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(path, index_label="window")
        logger.info(f"Evaluation finished! {len(results)} windows saved to {path}")

        return results

    @staticmethod
    def aggregate(path: Path) -> pandas.DataFrame:
        """Aggregate the metrics saved by ``evaluate``.

        Args:
            path: Path to the CSV file with per-window metrics.

        Returns:
            DataFrame with one row per aggregation (mean, median, var)
            and one column per error metric. The ``date, target_mean`` columns are ignored.
        """
        results = pandas.read_csv(path, index_col="window").drop(columns=["date", "target_mean"])
        return results.agg(["mean", "median", "var"])

    def path(self, split: str | None = None) -> Path:
        """Unique file path of the evaluation results, derived from all configurations.

        Format:
            <split>_<model_name>_<model_hash>_scale_<scale_hash>_feature_<feature_hash>_data_<data_hash>.csv
        """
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
            f"{split or 'all'}_{self.model_config.name}_{hashes['model']}"
            f"_scale_{hashes['scale']}"
            f"_feature_{hashes['feature']}"
            f"_data_{hashes['data']}.csv"
        )
        return EVALUATION_DIR / name
