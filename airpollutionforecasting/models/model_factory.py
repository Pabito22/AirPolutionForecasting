"""Factory that builds a model from its configuration."""

from airpollutionforecasting.config import ModelConfig
from airpollutionforecasting.models.base_model import BaseModel
from airpollutionforecasting.models.sarimax import SarimaxModel

DEFINED_MODELS: dict[str, type[BaseModel]] = {
    "sarimax": SarimaxModel,
    # "lstm": LSTMModel,
}


def create_model(config: ModelConfig) -> BaseModel:
    """Build an untrained model from ``config``.

    Raises:
        ValueError: If the model name is unknown or the params don't match
            the model's constructor.
    """
    if config.name not in DEFINED_MODELS:
        raise ValueError(
            f"Model '{config.name}' is not defined. Defined: {list(DEFINED_MODELS)}"
        )
    try:
        return DEFINED_MODELS[config.name](**config.params)
    except TypeError as error:  # unknown or missing constructor argument
        raise ValueError(
            f"Invalid params for model '{config.name}': {error}"
        ) from error
