"""Orchestrator for Feature Transformation."""

from pathlib import Path
from typing import Any

import joblib
import pandas
from loguru import logger

from airpollutionforecasting.config import DatasetConfig, FeatureConfig, TransConfigPipes, PROJ_ROOT
from airpollutionforecasting.feature_transform.feature_transformers import (
    BaseFeatureTransformer,
    MinMaxFeatureTransformer,
    StandardFeatureTransformer,
    PushForwardTransformer,
)

DEFINED_TRANSFORMATIONS: dict[str, type[BaseFeatureTransformer]] = {
    "min_max": MinMaxFeatureTransformer,
    "standard": StandardFeatureTransformer,
    "push_forward": PushForwardTransformer,
}


class FeatureTransformPipeline:
    """Orchestrator for data Scaling after feature creation step."""

    # Maps a transformation name to its transformer class.
    _transform_classes: dict[str, type[BaseFeatureTransformer]] = DEFINED_TRANSFORMATIONS

    def __init__(
        self,
        data_config: DatasetConfig,
        feature_config: FeatureConfig,
        transformation_config: TransConfigPipes,
    ):
        """Initialize FeatureTransformPipeline.

        Args:
            data_config: Dataset Configuration.
            feature_config: Feature configuration.
            transformation_config: Data Scaling/Transformation configuration.
        """
        self.data_config = data_config
        self.feature_config = feature_config
        self.transformation_config = transformation_config

    def create(self, feature_data: pandas.DataFrame, split: str) -> list[Path]:
        """Return scaled data as specified in the transformation config.

        Args:
            feature_data: data to be scaled.
            split: which data split is used (for example train, REMEMBER NOT TO FIT ON VALIDATION!)

        Notes:
            Files with scaled data are saved in
            ``<PROJ_ROOT>/data/feature_scaled/scaled_data/`` and named:

                <split>_scale_<scale_hash>_feature_<feature_hash>_data_<data_hash>.csv

            where ``<split>`` is "train", "val" or "test", ``<scale_hash>`` is the
            hash of the transformation configuration, ``<feature_hash>`` the hash
            of the feature configuration and ``<data_hash>`` the hash of the
            dataset configuration. The matching configurations are stored in
            ``logs/feature_config/<feature_hash>.yaml`` and
            ``logs/dataset_config/<data_hash>.yaml``. The same configurations
            therefore always map to the same file name, and different ones never
            overwrite each other, unless new original pipeline names were created.

            Fitted transformers are saved (one file per pipe) in
            ``<PROJ_ROOT>/data/feature_scaled/fitted_scalers/`` and named:

                <split>_<pipe_name>_scale_<scale_hash>_feature_<feature_hash>_data_<data_hash>.joblib

            where ``<pipe_name>`` comes from the configuration. Each file holds a
            ``dict`` ``{step_name: fitted_transformer}`` and can be loaded with
            ``joblib.load`` to transform validation/test data or to invert the
            transformation later.

        Returns:
            List ``[path_to_scaled_data, *paths_to_fitted_scalers]``; the scaler
            paths follow the order of the pipes in the configuration.
        """
        logger.info("Pipeline running on data!")

        if self.feature_config.output_cols != list(feature_data.columns):
            raise ValueError(
                f"feature_data cols do not match format expected by configuration "
                f"{self.feature_config.config_hash}."
            )

        if self.feature_config.output_cols != self.transformation_config.output_cols:
            raise ValueError(
                "Feature output configuration does not match the "
                "input expected by scaling configuration."
            )

        # Fitted transformers, kept so the same statistics can be applied to
        # validation/test data later. Key: (pipe name, step name).
        self.fitted_pipelines_: dict[tuple[str, str], BaseFeatureTransformer] = {}

        # One DataFrame per (pipe, step); concatenated column-wise at the end.
        pieces: list[pandas.DataFrame] = []

        for pipe in self.transformation_config.pipelines:
            # Raw columns of this pipe. Every step reads from this same block,
            # so the steps do NOT depend on each other (parallel, not chained).
            raw = feature_data[pipe.cols].copy()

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
                raw = trans.fit_transform(raw)

                #if the step already was used before, add a number to the end!
                if self.fitted_pipelines_.get((pipe.name, step.name))!=None:
                    new_step = step.name
                    stop_condition: bool = False
                    i: int = 1
                    while stop_condition == False:
                        new_step = f"{step.name}_{i}"
                        # if such a file exists increase the index and continue
                        if self.fitted_pipelines_.get((pipe.name, new_step))!=None:
                            i+=1
                            continue
                        else:
                            # such a step does not exist
                            stop_condition = True


                # Keep the fitted transformer for validation/test/inverse_transform.
                self.fitted_pipelines_[(pipe.name, new_step)] = trans

            # Make column names unique across pipes
            # "time" -> "time_pipe_name1".
            pieces.append(raw.add_suffix(f"_{pipe.name}"))

        # Place all blocks side by side. axis=1 adds columns; the pieces share the
        # original index, so rows stay aligned.
        result = pandas.concat(pieces, axis=1)

        data_path = self._save_data(result, split)
        scaler_paths = self._save_scalers(split)

        return [data_path, *scaler_paths]

    def _build_path(self, split: str, pipe_name: str | None = None) -> Path:
        """Build the target path for scaled data or for a fitted scaler.

        Args:
            split: data split ("train", "val" or "test").
            pipe_name: if None the path of the scaled data is returned,
                otherwise the path of the fitted scalers of that pipe.
        """
        base_dir = PROJ_ROOT / "data" / "feature_scaled"
        hashes = (
            f"scale_{self.transformation_config.config_hash}"
            f"_feature_{self.feature_config.config_hash}"
            f"_data_{self.data_config.config_hash}"
        )

        if pipe_name is None:
            return base_dir / "scaled_data" / f"{split}_{hashes}.csv"
        return base_dir / "fitted_scalers" / f"{split}_{pipe_name}_{hashes}.joblib"

    def _save_data(self, scaled_result: pandas.DataFrame, split: str) -> Path:
        """Save scaled data as csv; reuse the file if it already exists."""
        path = self._build_path(split)

        path.parent.mkdir(parents=True, exist_ok=True)
        # Write to a temp file first so a crash never leaves a half-written file.
        tmp_path = path.with_suffix(".csv.tmp")
        scaled_result.to_csv(tmp_path, index=False)
        tmp_path.replace(path)

        logger.info("Saved scaled data to {}", path)
        return path

    def _save_scalers(self, split: str) -> list[Path]:
        """Save the fitted transformers, one file per pipe.

        Each file contains ``{step_name: fitted_transformer}``.
        """
        paths : list[Path] = []
        for pipe in self.transformation_config.pipelines:
            path = self._build_path(split=split, pipe_name=pipe.name)
            fitted_steps: dict[str, BaseFeatureTransformer] = {}
            for step in pipe.steps:
                # get fitted transformer
                fit_trans = self.fitted_pipelines_.get((pipe.name, step.name))
                # add fitted step to the dics
                fitted_steps[step.name]= fit_trans

            # thing to dump for each pipe file: {"step_name": fitted_transformer}
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = path.with_suffix(".joblib.tmp")
            joblib.dump(fitted_steps, tmp_path)
            tmp_path.replace(path)
            logger.info("Saved fitted scalers of pipe '{}' to {}", pipe.name, path)
            paths.append(path)

        #TODO: What if 2 the same steps in the pipeline?
        return paths