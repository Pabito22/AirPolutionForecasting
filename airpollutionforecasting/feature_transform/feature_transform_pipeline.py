"""Orchestrator for Feature Transformation."""

from pathlib import Path
import pandas
from loguru import logger

from airpollutionforecasting.config import DatasetConfig, FeatureConfig, TransConfigPipes
from airpollutionforecasting.feature_transform.feature_transformers import (
    BaseFeatureTransformer, 
    MinMaxFeatureTransformer,
    StandardFeatureTransformer,
    PushForwardTransformer)

DEFINED_TRANSFORMATIONS: dict[str, type[BaseFeatureTransformer]] = {
            "min_max": MinMaxFeatureTransformer,
            "standard": StandardFeatureTransformer,
            "push_forward": PushForwardTransformer,
        }


class FeatureTransformPipeline:
    """Orchestrator for data Scaling after fearure creation step."""

     # Maps a feature type to its creator class.
    _transform_classes: dict[str, type[BaseFeatureTransformer]] = DEFINED_TRANSFORMATIONS

    def __init__(
        self,
        data_config: DatasetConfig,
        feature_config: FeatureConfig,
        transformation_config: TransConfigPipes,
    ):
        """Initialize FeatureCreator.

        Args:
        data_config: Dataset Configuration.
        feature_config: Feature configuration.
        transformation_config: Data Scaling/Transformation configuration."""
        self.data_config = data_config
        self.feature_config = feature_config
        self.transformation_config = transformation_config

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

        # Fitted transformers, kept so the same statistics can be applied to
        # validation/test data later. Key: (pipe name, step name).
        self.fitted_pipelines_: dict[tuple[str, str], BaseFeatureTransformer] = {}

        # One DataFrame per (pipe, step); concatenated column-wise at the end.
        pieces: list[pandas.DataFrame] = []

        for pipe in self.transformation_config.pipelines:
            # Raw columns of this pipe. Every step reads from this same block,
            # so the steps do NOT depend on each other (parallel, not chained).
            raw = feature_data[pipe.cols]

            for step in pipe.steps:
                # Fail early on an unknown transformation name from the YAML.
                if step.name not in self._transform_classes:
                    raise ValueError(
                        f"Transformation '{step.name}' is not defined. "
                        f"Defined: {list(self._transform_classes)}"
                    )

                # YAML params are constructor arguments. `or {}` handles steps
                # without params (e.g. `robust:` is parsed as None).
                trans = self._transform_classes[step.name](**(step.params or {}))

                # Fit on the raw columns and transform them in one go.
                # Returns a DataFrame with the original index and column names.
                out = trans.fit_transform(raw)

                # Keep the fitted transformer for validation/test/inverse_transform.
                self.fitted_pipelines_[(pipe.name, step.name)] = trans

                # Make column names unique across pipes and steps, e.g.
                # "time" -> "time_pipe_name1_standard".
                pieces.append(out.add_suffix(f"_{pipe.name}_{step.name}"))

        # Place all blocks side by side. axis=1 adds columns; the pieces share the
        # original index, so rows stay aligned.
        result = pandas.concat(pieces, axis=1)
        
        # TODO update pipeline
        # TODO Saving results with features
        # TODO Saving the pipelines for latter use

        return Path("Silly path")
