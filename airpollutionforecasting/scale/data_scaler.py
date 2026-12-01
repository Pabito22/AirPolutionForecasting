"""Orchestrator for data Scaling."""

from pathlib import Path
import pandas
from loguru import logger

from airpollutionforecasting.config import DatasetConfig, FeatureConfig, ScaleConfig


class DataScaler:
    """Orchestrator for data Scaling after fearure creation step."""

     # Maps a feature type to its creator class.
    _scale_classes: dict[str, type[BaseFeatureCreator]] = {
            "keep_cols": KeepColsCreator,
            "cos_sin_cols": SinCosCreator,
        }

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
        logger.info("Scaling data!")

        if self.feature_config.output_cols != feature_data.columns:
            raise ValueError(f"""feature_data cols do not match format expected by configuration
                             {self.feature_config.config_hash}.""")

        if self.feature_config.output_cols != self.scale_config.output_cols:
            raise ValueError(f"""Feature ouput configuration does not match the 
                        input expected by scaling configuration.""")
        


        # TODO: implement the base scaler, no_scale_scaler
        # TODO call no_scale_scaler
        # TODO return scaled path
        # TODO update pipeline

        return Path("Silly path")
