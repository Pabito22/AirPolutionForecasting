# Configuring transformation pipelines

Feature transformations (scaling etc.) are configured in `config/base.yaml`
under the `transformation_pipelines` key. They run **after** the feature
creation step, so they work on the columns produced by the `feature` section.
Their output is what the `model` section trains on, so the names you choose here
end up in the model configuration too. See
[How the configuration sections fit together](#how-the-configuration-sections-fit-together).

## Minimal example

```yaml
feature:
  keep_cols: [time, pm_10, temperature]
  cos_sin_cols:
    wind_direction: 360      # creates sin_wind_direction, cos_wind_direction

transformation_pipelines:
  pm_pipe:
    cols: [pm_10]
    transformations:
      standard:
        with_mean: false
      min_max:
        feature_range: [0, 1]

  weather_pipe:
    cols: [temperature]
    transformations:
      standard:              # no params -> defaults

  angle_pipe:
    cols: [sin_wind_direction, cos_wind_direction]
    transformations:
      push_forward:          # keep the values unchanged
```

## Structure

```yaml
transformation_pipelines:
  <pipe_name>:
    cols: [<column>, ...]
    transformations:
      <step_name>:
        <param>: <value>
```

| Key | Meaning |
|---|---|
| `<pipe_name>` | Name of the pipeline. Appended to the output column names and used in the saved file names, so pick something short and meaningful. |
| `cols` | Columns this pipeline processes. They must be **output columns of the feature step**: everything in `feature.keep_cols`, plus `sin_<col>` and `cos_<col>` for each entry in `feature.cos_sin_cols`. |
| `transformations` | Steps applied in the order written. |
| `<step_name>` | Must be one of the available transformations (below). |
| `<param>` | Passed as a keyword argument to the transformer's constructor. |

A step with no parameters can be left empty (`standard:`). YAML reads it as
`None`, and the loader turns it into `{}`, so the defaults are used.

## Available transformations

| Step name | Class | Parameters |
|---|---|---|
| `standard` | `StandardFeatureTransformer` | `with_mean` (bool), `with_std` (bool) |
| `min_max` | `MinMaxFeatureTransformer` | `feature_range` (two numbers, e.g. `[0, 1]`) |
| `push_forward` | `PushForwardTransformer` | none, returns the data unchanged |

An unknown step name raises
`ValueError: Transformation '<name>' is not defined` when the pipeline runs.

## Rules and behaviour

- **Steps are chained.** Each step is fitted on the output of the previous
  one. In `pm_pipe` above, `min_max` sees the data after `standard`.
- **Each step type can appear only once per pipe.** `transformations` is a
  YAML mapping, and a repeated key overwrites the earlier one. To apply the
  same transformation twice, you'd have to change the YAML to a list.
- **Output column names are `<column>_<pipe_name>`**, for example
  `pm_10_pm_pipe` and `sin_wind_direction_angle_pipe`. The rule lives in one
  function, `scaled_col_name` (in `airpollutionforecasting/utils.py`), which is
  used by `TransConfigPipes.output_cols` and by the pipeline.
- **A column not listed in any pipe is dropped** from the transformed output.
- **A column listed in two pipes appears twice**, once per suffix. That is
  allowed, but usually unintended.
- **Scaling steps need numeric columns.** A raw datetime column such as `time`
  will fail in `standard` or `min_max`. Put it in a `push_forward` pipe to keep
  it (for example a pipe called `raw` gives `time_raw`), or encode it with
  `cos_sin_cols`.
- **Fit on the train split only.** `create` fits the transformers, and
  `apply` reuses the saved train transformers for validation and test.

## What gets saved

Output files are named with the hash of each configuration. Changing the
`transformation_pipelines` section (even a single parameter) produces a new
hash and therefore new files, and old results are never overwritten. The
matching YAML is stored in `logs/transformation_pipelines/<hash>.yaml`.

| What | Where |
|---|---|
| Transformed data (csv) | `data/feature_scaled/scaled_data/` |
| Fitted transformers (joblib, one file per pipe) | `data/feature_scaled/fitted_scalers/` |

## How the configuration sections fit together

`config/base.yaml` has four sections that are processed in order. Each one
builds on the names defined by the one before it:

```
dataset ──► feature ──► transformation_pipelines ──► model
 names       which        which columns get            which scaled columns
 of columns  columns      scaled, and how;             are target, exog and
             exist after  pipe name is added           time
             feature      to column names
             creation
```

| Section | Dataclass | Defines | Is checked against |
|---|---|---|---|
| `dataset` | `DatasetConfig` | Where the data is, the column names used in the project (`column_mapping`), their types, and the train/val/test split dates. | Nothing, it is the starting point. |
| `feature` | `FeatureConfig` | Which of those columns are kept (`keep_cols`) and which are encoded as sin/cos (`cos_sin_cols`). | `dataset.column_mapping` values, when the config is loaded. |
| `transformation_pipelines` | `TransConfigPipes` | Which feature columns are scaled, by which steps, and under which pipe name. | `feature` output columns, when the pipeline runs. |
| `model` | `ModelConfig` | Which model to build and its parameters, including the column names it reads. | The data, when the model is fitted or used. |

### A complete example

```yaml
dataset:
  min_date: "2023-01-01T00:00:00"      # quote dates, see the note below
  max_date: "2025-12-31T23:00:00"
  path: data/raw/air_quality.csv
  column_mapping:                      # name in the csv -> name used in the project
    Time: time
    PM10: pm_10
    Temp: temperature
    WindDir: wind_direction
  column_types:                        # illustrative, use your own type names
    time: datetime
    pm_10: float
    temperature: float
    wind_direction: float
  data_split_dates:                    # train start/end, val start/end, test start/end
    - "2023-01-01T00:00:00"
    - "2024-12-31T23:00:00"
    - "2025-01-01T00:00:00"
    - "2025-06-30T23:00:00"
    - "2025-07-01T00:00:00"
    - "2025-12-31T23:00:00"

feature:
  keep_cols: [time, pm_10, temperature]
  cos_sin_cols:
    wind_direction: 360

transformation_pipelines:
  raw:
    cols: [time]
    transformations:
      push_forward:
  pipe_name1:
    cols: [pm_10]
    transformations:
      standard:
  weather_pipe:
    cols: [temperature]
    transformations:
      standard:
  angle:
    cols: [sin_wind_direction, cos_wind_direction]
    transformations:
      push_forward:

model:
  name: sarimax
  params:
    horizon: 24
    target: pm_10_pipe_name1
    order: [1, 0, 1]
    seasonal_order: [1, 0, 1, 24]
    exog_cols: [temperature_weather_pipe]
    time_col: time_raw
    max_history: 500
```

> **Dates must be quoted.** `yaml.safe_load` turns an unquoted date into a
> Python date object, and `datetime.fromisoformat` only accepts strings. The
> loader reports this as "Invalid or incomplete dataset configuration".

### How a column name changes along the way

Follow `PM10` through the example:

| Step | Name | Where it is defined |
|---|---|---|
| Column in the csv | `PM10` | the data file |
| After `dataset.column_mapping` | `pm_10` | `dataset.column_mapping` (the values are the names used from here on) |
| Feature output | `pm_10` | listed in `feature.keep_cols` |
| Pipeline output | `pm_10_pipe_name1` | `<column>_<pipe_name>`: `pm_10` was in `pipe_name1` |
| Model target | `pm_10_pipe_name1` | `model.params.target` |

The sin/cos columns follow the same path:

```
wind_direction ──► sin_wind_direction ──► sin_wind_direction_angle
(mapping)         (cos_sin_cols)         (pipe "angle")
```

The full list of columns the model can use is the output of the pipelines
(`TransConfigPipes.output_cols`). For the example above:

```
time_raw, pm_10_pipe_name1, temperature_weather_pipe,
sin_wind_direction_angle, cos_wind_direction_angle
```

### What each section reads from the previous one

**`dataset` → `feature`.** `FeatureConfig.load_config` collects the values of
`dataset.column_mapping` and rejects any entry of `keep_cols` or `cos_sin_cols`
that is not among them. Use the *mapped* names (`pm_10`), not the names in the
csv (`PM10`). The feature output columns are `keep_cols` followed by
`sin_<col>`, `cos_<col>` for each `cos_sin_cols` entry. A dataset column that
is in neither is dropped.

**`feature` → `transformation_pipelines`.** Every name in a pipe's `cols` must
be a feature output column. The pipeline checks that the data it receives has
exactly the feature output columns (in that order) before running. Pipes that
select a column which does not exist fail with a `KeyError` on the column name.

**`transformation_pipelines` → `model`.** The model reads the scaled files, so
every column name in `model.params` is a *pipeline output name*, that is
`<column>_<pipe_name>`:

- `target`: the column to predict, for example `pm_10_pipe_name1`.
- `exog_cols`: the regressors, for example `[temperature_weather_pipe]`.
- `time_col`: the timestamp column, for example `time_raw`. The `time` column
  only exists in the scaled files if some pipe contains it (here a
  `push_forward` pipe called `raw`). If no pipe contains it, the model needs a
  data frame that already has a `DatetimeIndex`.

The other parameters (`horizon`, `order`, ...) are constructor arguments of the
model class registered under `model.name`. They do not refer to other sections.

### Pipe names are part of the model configuration

Because the pipe name is appended to the column name, **renaming a pipe changes
the column names the model must use**. Nothing connects the two sections
automatically, so you have to keep them in sync by hand:

| You change | Then also change |
|---|---|
| a pipe name in `transformation_pipelines` | `model.params.target`, `exog_cols` and `time_col` if they use that pipe |
| which pipe a column is in | the same model parameters (the suffix changes) |
| a column name in `dataset.column_mapping` | `feature.keep_cols` / `cos_sin_cols`, the `cols` of the pipes, and the model parameters |
| `feature.keep_cols` (removing a column) | the `cols` of the pipe that used it |

Example: renaming `weather_pipe` to `weather` turns `temperature_weather_pipe`
into `temperature_weather`, so `exog_cols` has to become
`[temperature_weather]`. If you forget, the model raises
`ValueError: Columns missing from data: [...]` when it is fitted.

### Hashes: what changes when

Each section is hashed on its own and saved in `logs/<section>/<hash>.yaml`.

| Hash | Part of the scaled file names | Changes when you edit |
|---|---|---|
| dataset | yes (`data_<hash>`) | only the `dataset` section |
| feature | yes (`feature_<hash>`) | only the `feature` section |
| transformation | yes (`scale_<hash>`) | only the `transformation_pipelines` section |
| model | no | only the `model` section |

Renaming a pipe therefore creates *new* scaled files, and the old ones stay on
disk. Changing only the model parameters does not create new scaled files, the
model reuses the existing ones.

### Predictions are in scaled units

The model is trained on scaled data, so its predictions are scaled too. To get
back to the original units, load the fitted transformers of the target's pipe
(`data/feature_scaled/fitted_scalers/<split>_<pipe_name>_....joblib`) and call
`inverse_transform` on each step **in reverse order**. The transformers were fitted
on the original column names, so rename `pm_10_pipe_name1` back to `pm_10`
before inverting.

### Where mistakes are caught

| Mistake | Raised by | Error |
|---|---|---|
| Feature column not in `column_mapping` values | `FeatureConfig.load_config` | `ValueError` |
| Unquoted or invalid date | `DatasetConfig.load_config` | `ValueError` (invalid or incomplete dataset configuration) |
| Duplicate pipe names | `FeatureTransformPipeline.create` | `ValueError` |
| Data columns differ from the feature config | `create` / `apply` | `ValueError` |
| Pipe `cols` not in the data | `create` / `apply` | `KeyError` |
| Unknown step name | `create` | `ValueError` |
| `apply` before `create` for the train split | `apply` | `FileNotFoundError` |
| `target`, `exog_cols` or `time_col` not in the scaled data | the model (`fit` / `predict`) | `ValueError` |

The last row is the important one: the model section is **not** validated when
`ModelConfig` is loaded, so a wrong column name only shows up when you fit.

## Adding a new transformation

1. Subclass `BaseFeatureTransformer` in `feature_transformers.py` and
   implement `fit`, `transform` and `get_feature_names_out`.
2. Register it in `DEFINED_TRANSFORMATIONS` in
   `feature_transform_pipeline.py`, for example `"robust": RobustFeatureTransformer`.
3. Use the key as a step name in the YAML. Its parameters must match the
   constructor's arguments.
