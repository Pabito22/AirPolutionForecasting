# How the code fits together

This page explains how the YAML configuration, `config.py`, the transformation
pipeline and the transformers work together.

```
config/base.yaml ──► config.py ──► FeatureTransformPipeline ──► feature_transformers.py
   (what to do)     (parse, validate,   (orchestrate, save, load)      (the actual math)
                     hash, log)
```

## The components

| Component | Responsibility |
|---|---|
| `config/base.yaml` | Declares the dataset, the features and the transformation pipelines. |
| `config.py` | Parses each YAML section into a dataclass, validates it, hashes it and saves a copy to `logs/`. |
| `feature_transform_pipeline.py` | `FeatureTransformPipeline` reads the config objects, builds the transformers, runs them and saves the results. |
| `feature_transformers.py` | Transformer classes with an sklearn-style `fit` / `transform` API. They know nothing about YAML or files. |

## Config objects

Each YAML section has its own dataclass:

| YAML section | Dataclass | Loaded with |
|---|---|---|
| `dataset` | `DatasetConfig` | `DatasetConfig.load_config()` |
| `feature` | `FeatureConfig` | `FeatureConfig.load_config()` |
| `transformation_pipelines` | `TransConfigPipes` | `TransConfigPipes.load_config()` |

`TransConfigPipes` contains a list of `TransConfigPipe` (one per pipe), and each
of those contains a list of `TransformerConfig` (one per step, with `name` and
`params`).

```
TransConfigPipes
└── pipelines: [TransConfigPipe]
        ├── name, cols
        └── steps: [TransformerConfig]
                └── name, params
```

Every `load_config` follows the same pattern:

1. Read `config/base.yaml`.
2. Take its own section and validate it. For example, `FeatureConfig` rejects
   columns that are not in `dataset.column_mapping`.
3. Build the dataclass.
4. Call `register_config(...)` (from `SavedConfigMixin`).

### Hashing and `logs/`

`register_config` turns the raw YAML section into a canonical string (sorted
keys), takes the first 12 characters of its SHA-256 hash and stores it as
`config_hash`. It also writes the section to `logs/<section>/<hash>.yaml`
unless that file already exists.

- The same section always gives the same hash, and any change (even one
  parameter) gives a new one.
- Each hash covers **only its own section**. Changing `dataset` does not change
  the `feature` hash.
- Saved sections are in `logs/dataset/`, `logs/feature/` and
  `logs/transformation_pipelines/`.

## `FeatureTransformPipeline`

It is created with the three config objects:

```python
pipeline = FeatureTransformPipeline(data_config, feature_config, transformation_config)
```

It uses them in two ways:

- the **pipeline definitions** (`pipelines`, `cols`, `steps`) decide what runs,
- the **three hashes** are put into the output file names.

### `create`: train split

Fits new transformers. Call it on the train split only.

1. Check that pipe names are unique and the columns of `feature_data` match
   the feature config.
2. For each pipe, select `pipe.cols` from the data.
3. For each step, look up `step.name` in `DEFINED_TRANSFORMATIONS`, build the
   class with `step.params`, and call `fit_transform` on the output of the
   previous step.
4. Store each fitted transformer in `fitted_pipelines_` under
   `(pipe name, step key)`.
5. Add the suffix `_<pipe_name>` to the pipe's columns and concatenate all pipes
   side by side.
6. Save the data as csv and the fitted transformers as joblib, one file per pipe.

### `apply`: validation and test

Same as `create`, except that nothing is fitted. The transformers are loaded
from the train files (`fitted_split="train"`) and only `transform` is called,
so no statistics from validation or test data are used.

```
create(train)  ──►  data/feature_scaled/fitted_scalers/train_<pipe>_....joblib
                                         │
apply(val)  ◄────────── load ────────────┘
apply(test) ◄────────── load ────────────┘
```

## Files and names

| What | Location | Name |
|---|---|---|
| Transformed data | `data/feature_scaled/scaled_data/` | `<split>_scale_<h1>_feature_<h2>_data_<h3>.csv` |
| Fitted transformers | `data/feature_scaled/fitted_scalers/` | `<split>_<pipe_name>_scale_<h1>_feature_<h2>_data_<h3>.joblib` |

`h1`, `h2` and `h3` are the hashes of the transformation, feature and dataset
configs. The same configs always map to the same file, and a different config
never overwrites an old result. Files with identical names are overwritten.

A fitted-transformer file holds a dict `{step_key: fitted_transformer}` in step
order. `apply` finds the right transformer by recomputing the step keys with
`_unique_step_names`, so the keys must always be computed by that one function.

## Transformers

All transformers inherit from `BaseFeatureTransformer` and must implement
`fit`, `transform` and `get_feature_names_out`. They take and return DataFrames
and keep the index and column names. The pipeline treats every transformer the
same way, so adding a new one only requires registering it in
`DEFINED_TRANSFORMATIONS` (see *Configuring transformation pipelines*).

## Responsibilities at a glance

- **YAML**: what should happen.
- **`config.py`**: is the YAML valid, and what is its identity (hash)?
- **`FeatureTransformPipeline`**: in what order, on which columns, and where are the results saved?
- **Transformers**: how a single transformation computes its result.
