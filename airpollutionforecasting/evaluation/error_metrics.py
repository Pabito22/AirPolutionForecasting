"""Various error metrics for model evaluation."""

import pandas
import numpy


def mse(y_true: pandas.Series, y_false: pandas.Series) -> float:
    """Mean squared error."""
    return numpy.sum((y_true - y_false) ** 2) / len(y_true)


def rmse(y_true: pandas.Series, y_false: pandas.Series) -> float:
    """Root of mean squared error."""
    return numpy.sqrt(mse(y_true, y_false))  # fixed: was missing the sum


def mae(y_true: pandas.Series, y_false: pandas.Series) -> float:
    """Mean absolute error."""
    return numpy.abs(y_true - y_false).sum() / len(y_true)


def srmse(y_true: pandas.Series, y_false: pandas.Series) -> float:
    """Standardized RMSE: RMSE divided by the standard deviation of y_true.

    Unitless, so it can be compared across series or datasets with different
    scales. 0 is a perfect fit; 1 means the model is no better than always
    predicting the mean of y_true.
    """
    # ddof=0 (population std) matches the 1/N used in the MSE
    return rmse(y_true, y_false) / numpy.std(y_true, ddof=0)


def r2(y_true: pandas.Series, y_false: pandas.Series) -> float:
    """Coefficient of determination (R²).

    R² = 1 - SS_res / SS_tot, where
        SS_res = sum of squared residuals (the model's errors),
        SS_tot = sum of squared deviations of y_true from its mean
                 (the errors of a "predict the mean" baseline).

    Interpretation: the share of the variance in y_true that the model
    explains.
        1  -> perfect predictions
        0  -> no better than predicting the mean
        <0 -> worse than predicting the mean (possible on out-of-sample data)
    """
    ss_res = numpy.sum((y_true - y_false) ** 2)
    ss_tot = numpy.sum((y_true - numpy.mean(y_true)) ** 2)
    return 1 - ss_res / ss_tot


def mape(y_true: pandas.Series, y_false: pandas.Series) -> float:
    """Mean absolute percentage error, in percent.

    MAPE = 100 / N * sum(|y_true - y_pred| / |y_true|)

    Interpretation: on average, the predictions are off by this many percent
    of the true value. 0 is a perfect fit.

    Caveats:
        - Undefined if any y_true is 0 (division by zero), and it explodes
          for values close to 0.
        - Asymmetric: it penalizes over-predictions more than
          under-predictions, since an under-prediction can never exceed 100%
          error but an over-prediction has no upper bound.
        - Only meaningful for strictly positive data on a ratio scale
          (e.g. sales, demand), not for things like temperature in °C.
    """
    return 100 * numpy.sum(numpy.abs((y_true - y_false) / y_true)) / len(y_true)
