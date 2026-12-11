# Configuring transformation pipelines

Feature transformations (scaling etc.) are configured in `config/base.yaml`
under the `transformation_pipelines` key. They run **after** the feature
creation step, so they work on the columns produced by the `feature` section.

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
  `pm_10_pm_pipe` and `sin_wind_direction_angle_pipe`.
- **A column not listed in any pipe is dropped** from the transformed output.
- **A column listed in two pipes appears twice**, once per suffix. That is
  allowed, but usually unintended.
- **Pipe columns must be numeric** for scaling steps. A raw datetime column
  such as `time` will fail in `standard` or `min_max`. Convert it first or
  encode it with `cos_sin_cols`.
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

## Adding a new transformation

1. Subclass `BaseFeatureTransformer` in `feature_transformers.py` and
   implement `fit`, `transform` and `get_feature_names_out`.
2. Register it in `DEFINED_TRANSFORMATIONS` in
   `feature_transform_pipeline.py`, for example `"robust": RobustFeatureTransformer`.
3. Use the key as a step name in the YAML. Its parameters must match the
   constructor's arguments.
