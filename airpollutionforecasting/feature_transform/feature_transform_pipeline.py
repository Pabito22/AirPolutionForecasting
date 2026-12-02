"""Orchestrator for Feature Transformation."""

from pathlib import Path
import pandas
from loguru import logger

from airpollutionforecasting.config import DatasetConfig, FeatureConfig, ScaleConfig
from airpollutionforecasting.feature_transform.feature_transformers import (
    BaseFeatureTransformer, 
    MinMaxFeatureTransformer,
    StandardFeatureTransformer,
    PushForwardTransformer)

DEFINED_TRANSFORMATIONS: list[dict[str, type[BaseFeatureTransformer]]] = {
            "min_max": MinMaxFeatureTransformer,
            "standard": StandardFeatureTransformer,
            "push_forward": PushForwardTransformer,
        }


class FeatureTransformPipeline:
    """Orchestrator for data Scaling after fearure creation step."""

     # Maps a feature type to its creator class.
    _transform_classes: list[dict[str, type[BaseFeatureTransformer]]] = DEFINED_TRANSFORMATIONS

    def __init__(
        self,
        data_config: DatasetConfig,
        feature_config: FeatureConfig,
        scale_config: ScaleConfig,
    ):
        """Initialize FeatureCreator.

        Args:
        data_config: Dataset Configuration.
        feature_config: Feature configuration.
        scale_config: Data Scaling configuration."""
        self.data_config = data_config
        self.feature_config = feature_config
        self.scale_config = scale_config

    def create(self, feature_data: pandas.DataFrame) -> Path:
        """Return scaled data as specified in scale_config.

        Args:
        feature_data: data to be scaled.

        Returns:
        Path to the scaled data.

        """
        logger.info("Pipeline running on data!")
        # for pipe in pipelines_in_config:
        #   data = data[pipeline_cols]
        #   data = pipe.transform(data)
        #   for col in data.cols : data.rename_col(col, col_{pipe_name})
        #   result.concat(data)

        if self.feature_config.output_cols != feature_data.columns:
            raise ValueError(f"""feature_data cols do not match format expected by configuration
                             {self.feature_config.config_hash}.""")

        if self.feature_config.output_cols != self.scale_config.output_cols:
            raise ValueError(f"""Feature ouput configuration does not match the 
                        input expected by scaling configuration.""")
        

        # TODO create configuration for pipeline!
        # TODO update pipeline

        return Path("Silly path")
