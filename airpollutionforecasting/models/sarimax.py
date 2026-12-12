"""SARIMAX forecasting model implementing the common ``BaseModel`` interface."""

from pathlib import Path
from typing import Any, Self
from dataclasses import asdict

import joblib
import pandas
from loguru import logger
from statsmodels.tsa.statespace.sarimax import SARIMAX

from airpollutionforecasting.models.base_model import BaseModel
from airpollutionforecasting.config import ModelConfig


class SarimaxModel(BaseModel):
    """SARIMAX (seasonal ARIMA with exogenous regressors) for one target column.

    Only the fitted parameters are saved, not the statsmodels results object.
    In ``predict`` the model is rebuilt on the given history and the saved
    parameters are applied to it with ``filter``, so no refitting happens and
    any history can be used.

    Args:
        model_config: Model configuration. The following values are used:

            - ``pred_horizon``: Number of future steps to predict.
            - ``max_history``: In ``predict``, only the last ``max_history``
              rows of the history are used. Speeds up prediction on long
              histories.
            - ``params`` (all keys except ``target`` are optional):

              - ``target``: Name of the column to predict (e.g. ``"pm_10"``).
              - ``order``: ARIMA ``(p, d, q)``.
              - ``seasonal_order``: Seasonal ``(P, D, Q, s)``.
                ``(0, 0, 0, 0)`` disables it. Daily seasonality for hourly
                data is ``s=24``.
              - ``trend``: statsmodels trend (``None``, ``"c"``, ``"t"``,
                ``"ct"``).
              - ``exog_cols``: Exogenous columns (e.g. weather). ``None``
                means a model without exogenous variables.
              - ``time_col``: Column holding timestamps, used when the data
                has no DatetimeIndex (e.g. after reading the saved csv files).
              - ``maxiter``: Maximum number of optimizer iterations in ``fit``.
              - ``enforce_stationarity``: Constrain AR parameters to be
                stationary.
              - ``enforce_invertibility``: Constrain MA parameters to be
                invertible.
    """

    def __init__(self, model_config: ModelConfig):
        params = dict(model_config.params)

        try:
            target = params.pop("target")
        except KeyError as error:
            raise ValueError("SARIMAX requires `model.params.target` in the config.") from error

        super().__init__(horizon=model_config.pred_horizon, target=target)

        order = params.pop("order", (1, 0, 0))
        seasonal_order = params.pop("seasonal_order", (0, 0, 0, 0))
        exog_cols = params.pop("exog_cols", None)

        self.trend: str | None = params.pop("trend", None)
        self.time_col: str = params.pop("time_col", "time")
        self.maxiter: int = params.pop("maxiter", 50)
        self.enforce_stationarity: bool = params.pop("enforce_stationarity", True)
        self.enforce_invertibility: bool = params.pop("enforce_invertibility", True)
        self.model_config = model_config

        # Anything left over is a typo or an unsupported option; fail loudly
        # instead of silently ignoring it.
        if params:
            raise ValueError(f"Unknown SARIMAX params in config: {sorted(params)}")

        # YAML gives lists, statsmodels wants tuples.
        p, d, q = order
        sp, sd, sq, s = seasonal_order
        self.order: tuple[int, int, int] = (p, d, q)
        self.seasonal_order: tuple[int, int, int, int] = (sp, sd, sq, s)
        self.exog_cols: list[str] = list(exog_cols) if exog_cols else []
        self.max_history: int = model_config.max_history

        # Set by fit / load.
        self.params_: pandas.Series | None = None
        self.freq_: str | None = None

    # ------------------------------------------------------------------ API

    def fit(self, train: pandas.DataFrame, val: pandas.DataFrame | None = None) -> Self:
        """Estimate the SARIMAX parameters on ``train``.

        Args:
            train: Time-indexed data containing ``target`` and ``exog_cols``.
            val: Ignored. SARIMAX has no use for a validation set.

        Returns:
            The fitted model (``self``).
        """
        data = self._prepare(train, set_freq=True)
        endog, exog = self._split(data)

        logger.info(
            "Fitting SARIMAX{} x{} on {} rows, exog={}",
            self.order,
            self.seasonal_order,
            len(data),
            self.exog_cols or None,
        )
        results = self._build_model(endog, exog).fit(disp=False, maxiter=self.maxiter)
        self.params_ = results.params
        return self

    def predict(
        self,
        history: pandas.DataFrame,
        future_exog: pandas.DataFrame | None = None,
    ) -> pandas.DataFrame:
        """Predict ``horizon`` steps after the end of ``history``.

        Args:
            history: Time-indexed data that ends right before the first
                predicted step. Contains ``target`` and ``exog_cols``.
            future_exog: Exogenous values for the predicted steps (for example
                the weather forecast): ``horizon`` rows with ``exog_cols``.
                Required if the model uses exogenous columns.

        Returns:
            DataFrame indexed by the future timestamps with one column, ``target``.
        """
        self._check_fitted()
        data = self._prepare(history, set_freq=False)
        if self.max_history is not None:
            data = data.iloc[-self.max_history :]
        endog, exog = self._split(data)

        future = None
        if self.exog_cols:
            if future_exog is None:
                raise ValueError("future_exog is required when exog_cols is set.")
            missing = [c for c in self.exog_cols if c not in future_exog.columns]
            if missing:
                raise ValueError(f"future_exog is missing columns: {missing}")
            if len(future_exog) != self.horizon:
                raise ValueError(
                    f"future_exog must have {self.horizon} rows, got {len(future_exog)}."
                )
            future = future_exog[self.exog_cols].to_numpy()

        # filter() applies the saved parameters without refitting.
        results = self._build_model(endog, exog).filter(self.params_.to_numpy())  # type: ignore[union-attr]
        forecast = results.forecast(steps=self.horizon, exog=future)
        return forecast.to_frame(self.target)

    def save(self, path: Path) -> Path:
        """Save the config and fitted parameters needed to rebuild the model (joblib)."""
        self._check_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": asdict(self.model_config),  # plain dict, no pickled class
            "params": self.params_,
            "freq": self.freq_,
        }
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        joblib.dump(payload, tmp_path)
        tmp_path.replace(path)
        logger.info("Saved SARIMAX model to {}", path)
        return path


    @classmethod
    def load(cls, path: Path) -> Self:
        """Load a model saved with ``save``. Only load files you created."""
        payload = joblib.load(path)
        model = cls(ModelConfig(**payload["config"]))
        model.params_ = payload["params"]
        model.freq_ = payload["freq"]
        return model

    # -------------------------------------------------------------- helpers

    def _init_params(self) -> dict[str, Any]:
        """Constructor arguments, so ``load`` can rebuild the same model."""
        return {
            "horizon": self.horizon,
            "target": self.target,
            "order": self.order,
            "seasonal_order": self.seasonal_order,
            "trend": self.trend,
            "exog_cols": self.exog_cols,
            "time_col": self.time_col,
            "max_history": self.max_history,
            "maxiter": self.maxiter,
            "enforce_stationarity": self.enforce_stationarity,
            "enforce_invertibility": self.enforce_invertibility,
        }

    def _check_fitted(self) -> None:
        if self.params_ is None:
            raise RuntimeError("Model is not fitted. Call fit() or load() first.")

    def _prepare(self, df: pandas.DataFrame, set_freq: bool) -> pandas.DataFrame:
        """Return ``df`` with a DatetimeIndex that has a regular frequency.

        Raises if timestamps are irregular (missing or duplicated hours), since
        SARIMAX needs a regular time grid.
        """
        df = df.copy()
        if not isinstance(df.index, pandas.DatetimeIndex):
            if self.time_col not in df.columns:
                raise ValueError(
                    f"Data needs a DatetimeIndex or a '{self.time_col}' column."
                )
            df = df.set_index(pandas.DatetimeIndex(df[self.time_col])).drop(
                columns=self.time_col
            )

        if self.freq_ and not set_freq:
            freq: str | None = self.freq_
        else:
            index = pandas.DatetimeIndex(df.index)
            with pandas.option_context("future.infer_freq_returns_offset", True):
                inferred: Any = pandas.infer_freq(index)
            freq = inferred.freqstr if inferred is not None else None
        if freq is None:
            raise ValueError(
                "Could not infer a regular frequency: the timestamps have gaps "
                "or duplicates. Fill or remove them first."
            )
        df.index = pandas.DatetimeIndex(df.index, freq=freq)
        if set_freq:
            self.freq_ = freq

        needed = [self.target, *self.exog_cols]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            raise ValueError(f"Columns missing from data: {missing}")
        return df

    def _split(
        self, data: pandas.DataFrame
    ) -> tuple[pandas.Series, pandas.DataFrame | None]:
        """Split prepared data into the target series and the exogenous block."""
        exog = data[self.exog_cols] if self.exog_cols else None
        return data[self.target], exog

    def _build_model(
        self, endog: pandas.Series, exog: pandas.DataFrame | None
    ) -> SARIMAX:
        return SARIMAX(
            endog,
            exog=exog,
            order=self.order,
            seasonal_order=self.seasonal_order,
            trend=self.trend,
            enforce_stationarity=self.enforce_stationarity,
            enforce_invertibility=self.enforce_invertibility,
        )
