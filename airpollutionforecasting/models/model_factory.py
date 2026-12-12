"""Factory that builds a model from its configuration."""

from airpollutionforecasting.config import (
    ModelConfig,
    TransConfigPipes,
    FeatureConfig,
    DatasetConfig,
)
from airpollutionforecasting.models.base_model import BaseModel
from airpollutionforecasting.models.sarimax import SarimaxModel

DEFINED_MODELS: dict[str, type[BaseModel]] = {
    "sarimax": SarimaxModel,
    # "lstm": LSTMModel,
}


def create_model(
    model_config: ModelConfig,
    transformation_config: TransConfigPipes,
    feature_config: FeatureConfig,
    data_config: DatasetConfig,
) -> BaseModel:
    """Build an untrained model from ``config``.

    Raises:
        ValueError: If the model name is unknown or the model rejects its
            config (e.g. unknown keys in ``config.params``).
    """
    try:
        model_cls = DEFINED_MODELS[model_config.name]
    except KeyError as error:
        raise ValueError(
            f"Model '{model_config.name}' is not defined. Defined: {list(DEFINED_MODELS)}"
        ) from error
    return model_cls(model_config, transformation_config, feature_config, data_config)
