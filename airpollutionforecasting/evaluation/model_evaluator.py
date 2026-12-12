"""Class that evaluates results of various models."""

import pandas

# from airpollutionforecasting.evaluation.error_metrics import (
#    mse,
#    rmse,
#    mae,
#    mape,
#    r2,
#    srmse,
# )
from airpollutionforecasting.config import ModelConfig, TransConfigPipes


class ModelEvaluator:
    """Class that evaluates results of various models."""

    def __init__(
        self, model_config: ModelConfig, transformation_config: TransConfigPipes
    ):
        """Initialze class."""
        self.model_config = model_config
        self.transformation_config = transformation_config

    def evaluate(
        cls,
        y_true: pandas.DataFrame | pandas.Series,
        y_pred: pandas.DataFrame | pandas.Series,
    ):
        """Evaluate model and return the metrics."""
        pass
