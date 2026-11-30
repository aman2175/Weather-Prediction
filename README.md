# Rain tomorrow in Australia

Predicts whether it will rain tomorrow from today's weather. The target is `RainTomorrow`. Inputs are location, temperature, rainfall, humidity, pressure, cloud, wind, and whether it rained today. The date is not used as a feature.

The source file is the public Australian weather table: about 145,460 daily rows and 23 columns, from December 2008 through June 2017, across 49 locations. Rows missing `RainToday` or `RainTomorrow` are dropped, leaving 140,787 rows. Sunshine, evaporation, and cloud cover are missing on a large share of days.

## Split

Training uses years before 2015 (97,988 rows). Validation is 2015 (17,089 rows). Test is 2016–2017 (25,710 rows). A random split was tried first and replaced, so the model is not trained on weather that happens after the day it is asked to predict.

## Preparation

Numeric columns are filled with the column mean, then scaled to 0–1 with `MinMaxScaler`. Location, wind direction, and `RainToday` are one-hot encoded. Unknown categories at transform time are ignored.

## Model

Logistic regression (`liblinear`) is fit on the training years only.

| Split | Accuracy |
|-------|----------|
| Train | 85.19% |
| Validation | 85.41% |
| Test | 84.25% |

On the training confusion matrix, about 95% of dry days are called dry, and about 52% of rainy days are called rainy. Most days are dry, so accuracy stays high even when many rain days are missed.

The largest weights are wind gust speed, pressure, humidity in the afternoon, and rainfall. Sunshine and higher maximum temperature push the prediction toward no rain.

## Run

```bash
pip install pandas scikit-learn matplotlib seaborn plotly
jupyter notebook
```

Run the notebook from top to bottom. `weatherAUS.csv` must sit next to the notebook.

## Scope

One logistic regression model. No deployment, no class-weighting for the rain/no-rain imbalance, and no second model compared against this baseline.
