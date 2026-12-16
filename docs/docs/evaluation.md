# Model evaluation

The `ModelEvaluator` (`airpollutionforecasting/evaluation/model_evaluator.py`) measures how well a **trained** model forecasts. It does this by sliding a window over a data split and scoring every forecast.

## How it works

For a given split (`train`, `val` or `test`), the evaluator repeats these steps:

1. **Input:** take `max_history` rows (from the `model` config) and pass them to `model.predict`.
2. **Target:** take the next `pred_horizon` rows of `target_col`, directly after the input.
3. **Score:** compute every metric between the true values and the forecast.
4. **Move:** shift the window forward by `stride` rows and repeat.

`stride` defaults to `1`, so the window moves one time step at a time. This gives the most detailed evaluation, but it also means one `predict` call per row.



Requirements:

- The model must be trained first, otherwise a `ValueError` is raised.
- A split needs at least `max_history + pred_horizon` rows, otherwise a `ValueError` is raised.

## Metrics

Every metric compares the **true values** (`y_true`) with the **model's forecast** (`y_pred`) for one window. Each window contains `pred_horizon` values.

| Metric  | Formula                                          | Unit                | Perfect | Better is |
|---------|--------------------------------------------------|---------------------|---------|-----------|
| `mse`   | `mean((y_true - y_pred)²)`                       | target unit squared | 0       | lower     |
| `rmse`  | `sqrt(mse)`                                      | target unit         | 0       | lower     |
| `mae`   | `mean(abs(y_true - y_pred))`                     | target unit         | 0       | lower     |
| `mape`  | `100 * mean(abs(y_true - y_pred) / abs(y_true))` | percent             | 0       | lower     |
| `r2`    | `1 - SS_res / SS_tot`                            | unitless            | 1       | higher    |
| `srmse` | `rmse / std(y_true)`                             | unitless            | 0       | lower     |

### How to read them

- **`mse`**: the average squared error. Large mistakes are punished much more than small ones. Its unit is squared, so it is hard to interpret directly. Use `rmse` or `mae` to judge the size of the error.
- **`rmse`**: the typical size of the error, in the same unit as the target. It reacts more strongly to a few large misses than `mae` does.
- **`mae`**: the average absolute error, in the same unit as the target. "On average the forecast is off by this much." It is the easiest metric to explain.
- **`mape`**: the average error as a percentage of the true value. "On average the forecast is off by X%."
- **`r2`**: the share of the variance in the true values that the model explains.
    - `1`: perfect forecast.
    - `0`: no better than always predicting the mean of the window.
    - below `0`: worse than predicting the mean.
- **`srmse`**: `rmse` divided by the standard deviation of the true values (standardized RMSE). It is unitless, so it can be compared across series with different scales.
    - `0`: perfect forecast.
    - `1`: no better than predicting the mean.
    - above `1`: worse than predicting the mean.

`r2` and `srmse` are two views of the same thing: `r2 = 1 - srmse²`.

### Things to keep in mind

- **Scaled units.** Metrics are computed on the **scaled** data. `mse`, `rmse` and `mae` are therefore in scaled units, not in the original ones (e.g. µg/m³).
- **`mape` and zeros.** `mape` is undefined when a true value is `0` and explodes for values close to `0`. Scaling can move values towards or below zero, which makes `mape` unreliable. When in doubt, prefer `mae` and `rmse`.
- **`mape` is asymmetric.** Over-predictions are penalized more than under-predictions.
- **Short windows.** `r2` and `srmse` use the mean and standard deviation of **one window** (`pred_horizon` values). If the target is almost constant inside a window, they can become very large, very negative, or divide by zero. Look at the median and the full per-window results, not only the mean.
- **Argument order.** All metrics are called as `metric(y_true, y_pred)`. For `r2`, `srmse` and `mape`, swapping the arguments gives a different result.

## Saved results

`ModelEvaluator.evaluate(scaled_data, split, stride)` saves **all per-window metrics** (not aggregated) and returns them as a DataFrame.

- **Location:** `reports/evaluation/`
- **Format:** CSV with one row per window, one column per metric, and a `window` index column.

| window | mse | rmse | mae | mape | r2  | srmse |
|--------|-----|------|-----|------|-----|-------|
| 0      | ... | ...  | ... | ...  | ... | ...   |
| 1      | ... | ...  | ... | ...  | ... | ...   |

Window `i` starts at row `i * stride` of the split.

### Naming convention

```text
<split>_<model_name>_<model_hash>_scale_<scale_hash>_feature_<feature_hash>_data_<data_hash>.csv
```

| Part                | Meaning                                                              |
|---------------------|----------------------------------------------------------------------|
| `split`             | Split name passed to `evaluate` (`train`, `val`, `test`). `all` if none is given. |
| `model_name`        | `model.name` from the config, e.g. `sarimax`.                        |
| `model_hash`        | Hash of the `model` config section.                                  |
| `scale_hash`        | Hash of the `transformation_pipelines` section.                      |
| `feature_hash`      | Hash of the `feature` section.                                       |
| `data_hash`         | Hash of the `dataset` section.                                       |

Each hash is the first 12 characters of the SHA-256 of the canonical config section. The full configs are stored in `logs/<section>/<hash>.yaml`, so every result file can be traced back to the exact settings that produced it.

Example:

```text
val_sarimax_a1b2c3d4e5f6_scale_0f9e8d7c6b5a_feature_112233445566_data_aabbccddeeff.csv
```

Changing any config value changes its hash and therefore the file name, so results of different setups never overwrite each other. Running the same config again overwrites its own file.

The path can be rebuilt at any time:

```python
evaluator.path("val")
```

This raises a `ValueError` if one of the configs has no hash, i.e. it was not created with `load_config`.

## Aggregating

Aggregation is separate from evaluation, so the raw per-window scores always stay available. `ModelEvaluator.aggregate(path)` reads a saved CSV and returns the **mean**, **median** and **variance** of every metric:

| index  | mse | rmse | mae | mape | r2  | srmse |
|--------|-----|------|-----|------|-----|-------|
| mean   | ... | ...  | ... | ...  | ... | ...   |
| median | ... | ...  | ... | ...  | ... | ...   |
| var    | ... | ...  | ... | ...  | ... | ...   |

Usage:

```python
evaluator = ModelEvaluator(
    model_config, transformation_config, feature_config, data_config
)

results = evaluator.evaluate(scaled_data, split="val")  # per-window metrics (DataFrame)
path = evaluator.path("val")                            # where they were saved
summary = ModelEvaluator.aggregate(path)                # mean, median, var per metric
```

`aggregate` is a static method, so it can also be used later without a trained model, for example in a notebook:

```python
summary = ModelEvaluator.aggregate(Path("reports/evaluation/val_sarimax_....csv"))
```

## In the pipeline

`run_pipeline(stop_step="evaluate")` evaluates the model on the `train` and `val` splits and returns the path of the `val` results file.

!!! note
    With `stride=1`, evaluation makes one `predict` call per row, which can be slow on large splits (especially `train`). Pass a larger `stride`, e.g. `pred_horizon`, to speed it up. Keep in mind that results with a different `stride` are saved under the **same file name**, because the stride is not part of the name.