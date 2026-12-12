# 🏃‍♂️🌫️ AirPollutionForecasting

**Predicting when Kraków's air is clean enough to run in.**

## The Problem

Every winter, Kraków turns into one of the most polluted cities in Europe. Cold weather, coal and wood heating, and the city's basin-like geography trap fine particles close to the ground. For a runner, this means a simple question with no easy answer: *"Can I go out today without hurting my lungs?"*

Checking the current air quality tells me what's happening *now*. What I really want to know is what's coming: **when will the next clean-air window open?**

## The Idea

Instead of guessing, I'm training a deep learning model to answer that question for me.

The model receives:

- 🕰️ **Past weather data** (temperature, wind, humidity, pressure, ...)
- 💨 **Past PM10 concentrations**
- 🌦️ **Weather forecasts** for Kraków

and predicts the **mean PM10 concentration for each of the next X hours**.

If the forecast shows a low-pollution window tomorrow morning, that's when I lace up my shoes.

## Data

The model is trained on data from two sources:

| Source | What it provides |
|---|---|
| [GIOŚ](https://www.gov.pl/web/gios) (Chief Inspectorate for Environmental Protection, Poland's national air-quality agency) | Measured PM10 concentrations |
| [OpenWeatherMap](https://openweathermap.org/api) | Historical weather data and forecasts |

I collected data from **2016 to 2025**. To keep the evaluation honest, **the final year (2025) is locked away**. It's used exactly once, to evaluate the final model, so the reported performance isn't tuned to data the model has already seen.

## Data Analysis

The exploratory analysis lives in the [notebooks](notebooks/), including how pollution changes with the seasons, the time of day and the weather.


## Project Organization

```
├── LICENSE            <- Open-source license if one is chosen
├── Makefile           <- Makefile with convenience commands like `make data` or `make train`
├── README.md          <- The top-level README for developers using this project.
├── data
│   ├── cleaned        <- Cleaned, combined data (1 step afterr raw).
│   ├── processed      <- The final, canonical data sets for modeling.
|   ├── feature        <- Features created based on configurations
|   |                        `feature_{featore config hash}_data_{data config hasg}.`
│   └── raw            <- The original, immutable data dump.
|
├── eda
│   ├── ts_correlation <- utils for aoutocorrelation and lagged correlation of covariates
│   └── ts_stationarity <- utils for checking stationarity of time series
|
├── logs               <- configuration used for data creation (hashed names are used for created data)
|
├── docs               <- A default mkdocs project; see www.mkdocs.org for details
│
├── models             <- Trained and serialized models, model predictions, or model summaries
│
├── notebooks          <-  Naming convention is a number (for ordering), the creator's initials, and a short `-` delimited description, e.g.
|   ├── README.md      <-  Info about config used for EDA puprposes (notebooks 2-4)
│   ├── 1-PW-Data-set-preparation   <- How data was collected from other project
│   ├── 2-PW-initial-EDA    <-EDA, periods,plots, boxplots, correlations, min max values etc
│   ├── 3-PW-..             <- MSTL, periods, trend
│   └── 4-PW ..            <- Autocorrelation, lagged correlation, stationarity test
│
│
├── pyproject.toml     <- Project configuration file with package metadata for
│                         airpollutionforecasting and configuration for tools like black
│
├── references         <- Data dictionaries, manuals, and all other explanatory materials.
│
├── reports            <- Generated analysis as HTML, PDF, LaTeX, etc.
│   └── figures        <- Generated graphics and figures to be used in reporting
│
├── requirements.txt   <- The requirements file for reproducing the analysis environment, e.g.
│                         generated with `pip freeze > requirements.txt`
│
├── setup.cfg          <- Configuration file for flake8
│
└── airpollutionforecasting   <- Source code for use in this project.
    │
    ├── __init__.py             <- Makes airpollutionforecasting a Python module
    │
    ├── config.py               <- Store useful variables and configuration
    │
    ├── data              <- Scripts to download or generate data
    │   ├── __init__.py
    │   ├── data_validator.py    <- Validates weather data meets all criterria for good quality
    │   └── loader.py            <- Loads the data from the local csv file
    |
    ├── features             <- Code to create features for modeling
    │   ├── __init__.py
    │   ├── base_feature_creator.py    <- Base for all feature creators.
    │   └── feature_creator.py            <- Feature Creation Orchestrator.
    │
    ├── featuress_transform         <- Code for scaling and transforming features used for modelling
    │   ├── __init__.py
    │   ├── feature_transform_pipeline.py    <- Orchestrator for feature scaling.
    │   └── feature_transformers.py            <- Feature Scalers and transformers.
    |
    ├── models         <- Code for scaling and transforming features used for modelling
    │   ├── __init__.py
    │   ├── model_factory.py             <- Model Factories
    │   ├──base_model.py            <- Defines models API.
    │   └── ...                     <- implementations of various models (SARIMAX, ..)
    |
    ├── evaluation         <- Model evaluation utilities
    │   ├── __init__.py
    │   ├── error_metrics.py        
    │   └── model_evaluator.py            <- Evaluates models on the given set.
    │
    ├── pipeline.py             <- orchestrator for each of pipeline steps (load, validate, split,..,predict,..)
    │
    └── plots.py                <- Code to create visualizations
```

--------
