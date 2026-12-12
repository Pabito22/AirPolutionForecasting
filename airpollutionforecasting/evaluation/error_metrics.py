"""Various error metrics for model evaluation."""

import pandas

def mse(y_true: pandas.Series, y_false: pandas.Series)-> float:
    """Mean squared error."""
    return 