"""Generates reports based on model results and configurations."""


from collections import defaultdict
from typing import Callable
from loguru import logger
from pathlib import Path

import pandas, numpy

from airpollutionforecasting.config import (
    REPORTS_DIR,
    DatasetConfig,
    FeatureConfig,
    ModelConfig,
    TransConfigPipes,
    RaportConfig,
)
from airpollutionforecasting.models.base_model import BaseModel
from airpollutionforecasting.models.model_factory import create_model
from airpollutionforecasting.evaluation.model_evaluator import ModelEvaluator
from airpollutionforecasting.plots import plot_forecast

class Reporter:
    """Generates .md reports based on model results, configs ans plots."""

    def __init__(self,
            model_config: ModelConfig,
            transformation_config: TransConfigPipes,
            feature_config: FeatureConfig,
            data_config: DatasetConfig,
        ):
        """Initialize class."""
        self.model_config = model_config
        self.transformation_config = transformation_config
        self.feature_config = feature_config
        self.data_config = data_config

    def generate(self,raport_config:RaportConfig, model: BaseModel, model_evaluator:ModelEvaluator,  train_data: pandas.DataFrame, val_data: pandas.DataFrame, test_data: pandas.DataFrame|None = None,
                 )->Path:
        """Generates Report based on the experiment results.
        
        """

        logger.info("Generating report.")

        # check if model is fitted already and load it
        if not model.is_trained():
            raise ValueError("Model was not fitted before!.")

        for split in ["train, val"]:

            # get the path to the evaluated data
            eval_path = model_evaluator.path(split)
            eval_metrics = pandas.read_csv(eval_path)
            eval_metrics['date'] = pandas.to_datetime(eval_metrics['date'])
            #TODO: u need to store them somewhere to save them in reports
            eval_metrics_agg = ModelEvaluator.aggregate(eval_path)


            worse_date = eval_metrics.iloc[eval_metrics['rmse'].argmax()]['date']
            # pick the best date among windows with relatively high pm10 values:
            # target_mean above the 75th percentile of all windows (75% of windows are lower)
            threshold = eval_metrics["target_mean"].quantile(0.75)
            filtr = eval_metrics[eval_metrics["target_mean"] > threshold]
            best_date = filtr.iloc[filtr['rmse'].argmin()]['date']
            best_date = filtr.iloc[filtr['rmse'].argmin()]['date']
            random_date = eval_metrics.iloc[numpy.random.randint(len(eval_metrics))]['date']

            # What this reporter can have as config
            # units passed to plot forecast
            # based on what data the report shiould be build (only val or val and train or test)



            history, truth, predict = self._generate_data_to_plot(worse_date, data, model)
            plot_forecast(
                    history, truth, predict,
                    metric_value=eval_metrics["rmse"].max(),
                    metric_unit="scaled units",
                    time_col=self.model_config.time_col,
                    target_col=self.model_config.target_col,
                    save_path=REPORTS_DIR / "figures" / "worst_window.png",
                )
            #TODO: if you create many plots in a loop, call plt.close(fig) after saving each one,

        

        



        #TODO: make a reverse trandformation on the scaled target so that u plot real and not 
        # scaled data!
        #TODO: Create GIFS/PLOTS for 10 worst in winter, 10 normal in winter and 10 best in winter
        #TODO: RMSSE to align with other models
        #TODO: put aggregated metrics to .md

    
    def _generate_data_to_plot(self, date: pandas.DatetimeIndex, 
                               data_for_prediction: pandas.DataFrame, model: BaseModel)-> tuple[pandas.DataFrame]:
        """Generate data for latter plotting.
        
        Returns: history, target_true, target_prediction."""

        history = data_for_prediction[data_for_prediction[self.model_config.time_col]<=date].iloc[-self.model_config.max_history:]
        predict = model.predict(history=history)
        truth = data_for_prediction[data_for_prediction[self.model_config.time_col]>date].iloc[:self.model_config.pred_horizon]

        return history, truth, predict