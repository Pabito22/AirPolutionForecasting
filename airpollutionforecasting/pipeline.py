"""Orchestrator for each pipeline steps."""

from typing import Literal
from pathlib import Path
import pandas

from airpollutionforecasting.data.loader import DataLoader
from airpollutionforecasting.data.data_validator import DataValidator
from airpollutionforecasting.data.splitter import DataSplitter
from airpollutionforecasting.config import (
    DatasetConfig,
    FeatureConfig,
    TransConfigPipes,
    ModelConfig,
)
from airpollutionforecasting.features.feature_creator import FeatureCreator
from airpollutionforecasting.feature_transform.feature_transform_pipeline import (
    FeatureTransformPipeline,
)
from airpollutionforecasting.utils import load_data_from_path
from airpollutionforecasting.models.model_factory import create_model
from airpollutionforecasting.evaluation.model_evaluator import ModelEvaluator


from loguru import logger


def run_pipeline(
    stop_step: Literal[
        "load", "validate", "split", "feature", "scale", "train", "evaluate"
    ] = "split",
) -> None | pandas.DataFrame | Path | list[Path]:
    """Run pipeline till the stop_step.

    Args:
        stop_step: Allowed values:
            load - loads the data
            validate - validates if the data is clean
            split - splits data into train, validation and test sets
            feature - creates features
            scale - scales/transforms the features
            train - trains the model (or loads it if already trained)
            evaluate - evaluates the model on the train and val sets

    Returns result of the last step.
    """
    logger.info(f"Running pipeline until {stop_step}...")

    data_config = DatasetConfig.load_config()
    feature_config = FeatureConfig.load_config()

    # 1. Load
    loader = DataLoader(data_config=data_config)
    loaded_data = loader.load()

    if stop_step == "load":
        return loaded_data

    # 2. Validate
    validator = DataValidator(data_config=data_config)
    validator.validate(loaded_data=loaded_data)

    if stop_step == "validate":
        return None

    # 3. Split
    splitter = DataSplitter(data_config=data_config)
    split_files = splitter.split(loaded_data=loaded_data)

    logger.info(f"Data successfully split: {split_files}")

    if stop_step == "split":
        return split_files

    # 4. Feature creation

    logger.info("Creating features based on the config..")

    # load the data produced by split step
    train_data = load_data_from_path(data_path=split_files[0], datetime_cols=["time"])
    val_data = load_data_from_path(data_path=split_files[1], datetime_cols=["time"])
    test_data = load_data_from_path(data_path=split_files[2], datetime_cols=["time"])

    # create the features as in configuration
    feature_creator = FeatureCreator(
        data_config=data_config, feature_config=feature_config
    )

    feature_files: list[Path] = [
        feature_creator.create(train_data, "train"),
        feature_creator.create(val_data, "val"),
        feature_creator.create(test_data, "test"),
    ]

    # TODO: make other steps utilize the new saving files functionality
    # TODO: test your solution

    logger.info(f"Features successfully created: {feature_files}")

    if stop_step == "feature":
        return feature_files

    # 5. Feature Transformation/Scaling

    logger.info("Scaling and Transforming the features based on the config..")

    # load the config
    transformation_config = TransConfigPipes.load_config()

    # load the data created in the last step
    train_feature = load_data_from_path(
        data_path=feature_files[0], datetime_cols=["time"]
    )
    val_feature = load_data_from_path(
        data_path=feature_files[1], datetime_cols=["time"]
    )
    test_feature = load_data_from_path(
        data_path=feature_files[2], datetime_cols=["time"]
    )

    feature_scaler = FeatureTransformPipeline(
        data_config=data_config,
        feature_config=feature_config,
        transformation_config=transformation_config,
    )

    scaled_features_paths: list[Path] = [
        feature_scaler.create(train_feature, split="train")[0],
        feature_scaler.apply(val_feature, split="val")[0],
        feature_scaler.apply(test_feature, split="test")[0],
    ]
    if stop_step == "scale":
        return scaled_features_paths

    # 6.Model Training

    # 6. Model Training
    model_config = ModelConfig.load_config()
    train_scaled_data = load_data_from_path(
        scaled_features_paths[0], datetime_cols=[model_config.time_col]
    )
    val_scaled_data = load_data_from_path(
        scaled_features_paths[1], datetime_cols=[model_config.time_col]
    )
    model = create_model(
        model_config, transformation_config, feature_config, data_config
    )
    if model.is_trained():
        model = type(model).load(
            model_config, transformation_config, feature_config, data_config
        )
    else:
        model.fit(train_scaled_data).save()

    if stop_step == "train":
        return model.path

    # 7. Evaluate
    model_evaluator = ModelEvaluator(
        model_config=model_config,
        transformation_config=transformation_config,
        feature_config=feature_config,
        data_config=data_config,
    )
    model_evaluator.evaluate(scaled_data=train_scaled_data, split="train")
    model_evaluator.evaluate(scaled_data=val_scaled_data, split="val")

    return model_evaluator.path("val")

    # 8. Generate report.


if __name__ == "__main__":
    run_pipeline()
