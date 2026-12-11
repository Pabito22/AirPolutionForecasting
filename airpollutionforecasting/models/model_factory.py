"""Model Factory."""
from airpollutionforecasting.models.base_model import BaseModel
from airpollutionforecasting.config import ModelConfig



MODELS: dict[str, type[BaseModel]] = {
    "sarimax": BaseModel
}




class ModelFactory:
    """Generate model instances as in config"""

    _defined_models: dict[str, type[BaseModel]] = MODELS

def create_model(cls, config: ModelConfig) -> BaseModel:
    if config.name not in MODELS:
        raise ValueError(f"Model '{config.name}' is not defined. Defined: {list(MODELS)}")
    return MODELS[config.name](**config.params)