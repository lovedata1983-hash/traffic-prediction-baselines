# Traffic prediction baselines: how good are simple models on METR-LA and PEMS-BAY?

A traffic prediction model is only as good as the baseline it beats. This repository scores six simple ones on METR-LA and PEMS-BAY, the open datasets that many papers on speed forecasting use: the last value, the same time last week, the average and the median by hour of the week, a linear model and gradient boosting. It also measures which evaluation mistakes make a model look better than it is.

```bash
git clone https://github.com/lovedata1983-hash/traffic-prediction-baselines.git && cd traffic-prediction-baselines
pip install -r requirements.txt
python run_benchmark.py    # downloads 193 MB once, then about 4 minutes on a desktop with 24 cores
```

```python
import traffic_baselines as tb

speeds = tb.clean(tb.read_raw(tb.download('metr-la')))      # 0 becomes missing, regular clock
baselines, truth, times = tb.forecast(speeds, steps=12)     # 60 minutes ahead, every baseline
tb.scores(baselines['Last value'], truth)                   # MAE, RMSE, MAPE
```

## Who is this for?

Data scientists and researchers who forecast traffic speed or travel time. Use it to:

- Check whether your model beats simple baselines on the same sensors and times
- Prepare METR-LA and PEMS-BAY without the usual errors
- Measure what a wrong split or a missing value rule does to your score

## The result in short

![Mean absolute error of six baselines at 15, 30 and 60 minutes on both datasets. Gradient boosting has the lowest error at every horizon.](images/error_by_horizon.png)

Each line is one baseline. Lower is better.

- **Of the six, gradient boosting has the lowest error at every horizon.** It sees one sensor at a time and no map. At 60 minutes it misses by 3.72 mph on METR-LA and 2.04 mph on PEMS-BAY.
- **A graph neural network does better.** DCRNN (2018) reports lower errors at every horizon, 3.56 and 1.98 mph at 60 minutes. That is 0.16 and 0.06 mph less.
- **The median by hour of the week is a strong rule without a model.** On METR-LA at 60 minutes it scores 3.99 mph, better than the linear model (4.09). It looks at no recent reading at all.
- **The best rule without a model depends on the horizon.** At 15 minutes it is the last value on both datasets. At 60 minutes it is the hour-of-week median on both.
- **One data error changes the ranking.** METR-LA stores missing readings as 0 mph. Keep them and the error of the hour-of-week average goes from 4.25 to 7.15 mph, which flatters every model you compare with it.

## Results

Mean absolute error (MAE) in mph on the last 20% of each period. Lower is better.

| Dataset | Model | 15 minutes | 30 minutes | 60 minutes |
|:--|:--|--:|--:|--:|
| METR-LA | Last value | 3.50 | 4.21 | 5.38 |
| | Same time last week | 5.64 | 5.64 | 5.64 |
| | Hour-of-week average | 4.25 | 4.25 | 4.25 |
| | Hour-of-week median | 3.98 | 3.98 | 3.99 |
| | Linear model | 3.25 | 3.73 | 4.09 |
| | Gradient boosting | **2.90** | **3.35** | **3.72** |
| | *DCRNN, as published* | *2.67* | *3.08* | *3.56* |
| PEMS-BAY | Last value | 1.59 | 2.17 | 3.04 |
| | Same time last week | 2.81 | 2.81 | 2.81 |
| | Hour-of-week average | 2.74 | 2.74 | 2.74 |
| | Hour-of-week median | 2.64 | 2.64 | 2.64 |
| | Linear model | 1.61 | 2.09 | 2.38 |
| | Gradient boosting | **1.38** | **1.76** | **2.04** |
| | *DCRNN, as published* | *1.31* | *1.66* | *1.98* |

The DCRNN rows come from the [authors' README](https://github.com/liyaguang/DCRNN#metric-for-different-horizons-and-datasets). They are lower than in Table 1 of [the paper](https://arxiv.org/abs/1707.01926), because the authors fixed a bug in October 2018. We did not run that model. The paper also keeps the last 20% for testing and leaves missing values out of the score, but its windows can differ from ours by a few minutes. We have no interval for that comparison. Newer models report lower errors.

RMSE, MAPE and a 95% interval for each gap to gradient boosting are in `results/benchmark.csv`. The intervals resample whole days. None of them includes zero.

Three other pairs are ties, with an interval that includes zero (`results/pairs.csv`):

- The hour-of-week average and the last value on METR-LA at 30 minutes
- The hour-of-week average and the same time last week on PEMS-BAY, at every horizon
- The linear model and the last value on PEMS-BAY at 15 and 30 minutes

Choose the statistic to match the score. The median has the lower absolute error, the average has the lower RMSE (7.93 against 8.57 on METR-LA at 60 minutes).

The comparison leaves out every model that looks at neighboring sensors. Only the learned models use both the recent readings and the weekly pattern, so part of their lead is extra information.

### The average hides the traffic jams

Only 12% of the METR-LA test readings are under 40 mph. These are the ones a driver cares about. At 60 minutes:

| Model on METR-LA | Actual speed under 40 mph | 40 mph and over |
|:--|--:|--:|
| Last value | 13.42 | 4.25 |
| Same time last week | 14.41 | 4.41 |
| Hour-of-week average | 13.32 | 2.98 |
| Hour-of-week median | 13.66 | 2.62 |
| Linear model | 11.88 | 2.99 |
| Gradient boosting | 11.89 | 2.57 |

At this horizon gradient boosting is level with the linear model in slow traffic, so its lead comes from free-flowing roads. At 15 minutes it also leads in slow traffic, 7.57 against 8.06 mph. On PEMS-BAY it leads in both at every horizon. Publish this split next to the average.

## Which mistakes make a traffic forecasting model look better than it is?

We made each mistake on purpose on METR-LA and measured it. All rows are in `results/mistakes.csv`. These are single runs with one seed and no intervals, on one dataset. Read the size of an effect as an example.

| Mistake | MAE done right | MAE with the mistake |
|:--|--:|--:|
| Train on random rows of the whole period, boosting with a date feature, 60 minutes | 3.73 | 3.58 |
| The same without the date feature | 3.69 | 3.64 |
| Compute the hour-of-week average over the whole period, test weeks included, 60 minutes | 4.22 | 4.03 |
| The same average as a feature in boosting | 3.69 | 3.56 |
| Average the 5 to 60 minute errors and call it the one-hour error, last value | 5.38 | 4.24 |
| Fill gaps by interpolation, last value at 15 minutes, only forecasts made inside a gap | 7.25 | 3.29 |
| Keep zeros in the baseline you compare with, hour-of-week average, 60 minutes | 4.25 | 7.15 |

The first four rows score one in five timestamps of the test period and use a larger boosting model than the benchmark (255 leaves, no early stopping), so they compare with each other only. Each row makes one mistake and keeps the rest right.

1. **The future in the training data.** It gets in by two doors. With a random split the model trains on the minutes around every test row: 1% to 4% less error here. With an average over the whole period the test weeks are part of the feature: 3% to 5% less error. Part of either drop can come from training on more recent weeks. Split by time first, then compute every average from the training period.
2. **Averaged horizons.** The mean over the next 12 steps is 21% lower than the error at 60 minutes. Report each horizon.
3. **Interpolation across gaps.** A straight line to the next reading uses a reading from the future. Only 1% of our forecasts start inside a gap, so the total moves just from 3.50 to 3.46. On sparser data the effect grows. Carry the last reading forward.
4. **Zeros as speeds.** This one works through the baseline. Against the damaged average a correct gradient boosting model looks 48% better. Against the correct average it is 12% better and against the median 7%.
5. **A loss that does not match the metric.** The same boosting model trained on squared error has an MAE of 3.85 at 60 minutes against 3.72 with absolute error. Its RMSE is the better one, 7.23 against 7.59. Pick the metric first and train every model for it. Otherwise you compare losses and call them models.

## How do I handle zeros and missing values in METR-LA?

Turn every 0 into a missing value before you do anything else. In METR-LA 8.1% of the readings are 0. They are outages: at 2,148 of the 34,272 time steps all 207 sensors read 0 at once and 91% of the zeros sit in gaps of an hour or more. PEMS-BAY has 0.003% zeros.

PEMS-BAY has another trap. The clock jumps from 1:55am to 3:00am on March 12, 2017 when daylight saving time starts and the file has no rows for the lost hour. No data is lost: the hour from 2 to 3 am did not exist that night. But row numbers and clock times no longer match, so "12 rows later" is two hours later on the clock. `clean()` adds 12 empty rows there, so one row is always five minutes of clock time:

```python
raw = tb.read_raw(tb.download('metr-la'))     # 57 MB, checked by hash
speeds = tb.clean(raw)                        # 0 becomes missing, regular clock
train_end, validation_end = tb.split(speeds.index)
```

## How do I test my own model against these baselines?

Predict for the same times and sensors and score it with the same function:

```python
steps = 12                                                # 60 minutes
baselines, truth, times = tb.forecast(speeds, steps)      # each baseline: times x sensors
tb.scores(my_prediction, truth)                           # MAE, RMSE, MAPE on real readings only
tb.day_bootstrap(my_prediction - truth, baselines['Gradient boosting, absolute loss'] - truth, times)
```

The last line gives a 95% interval for the difference in MAE. If it includes zero, the test period is too short to call a winner.

All learned baselines use the same features: the last 12 readings, the minutes since the last real reading, the hour-of-week average now and at the target time and the clock at the target time. The averages come from the training period only. One pooled model per horizon serves all sensors. It trains on 1.5 million random rows of the training period.

## What can I use when I need more than these two datasets?

METR-LA and PEMS-BAY are old and cover freeways in two places. Other sources for speed or travel time models:

| Source | What it has | Access |
|:--|:--|:--|
| [Caltrans PeMS](https://pems.dot.ca.gov/) | Flow, occupancy and speed for California freeways. During the current upgrade the site offers recent 5-minute files and the station list | Free |
| [LargeST](https://github.com/liuxu77/LargeST) | Traffic flow from 8,600 California sensors, 2017 to 2021, with lanes and direction per sensor | Free, CC BY-NC 4.0 |
| [TomTom Traffic Stats sample](https://marketplace.databricks.com/details/2fef5730-7ec7-498f-bd46-e53d5eb61e53/TomTom_Traffic-Stats) | Hourly speeds per road segment, local roads included, for parts of Los Angeles, Austin, London and Melbourne | Free sample on Databricks Marketplace, under TomTom's terms |

We have not run the baselines on these three.

## Limits

- The test periods are short: 23 days on METR-LA and 36 on PEMS-BAY. Neither has a winter.
- The models see one sensor at a time. Readings from upstream and downstream should help and are the first thing to add.
- We used one random seed and did not tune the models. The hour-of-week average has no correction for holidays.
- Speeds come from loop detectors on freeways. Results say little about city streets.

## Files and tests

| File | What it does |
|:--|:--|
| `traffic_baselines.py` | Download, cleaning, split, features, models and scores |
| `run_benchmark.py` | Scores the six models on both datasets, writes `results/` |
| `mistakes.py` | Makes each mistake on purpose on METR-LA, about 4 minutes |
| `plot.py` | Draws the chart |

`pip install pytest && pytest` runs the tests without a download. The benchmark needs about 3 GB of memory.

The code is under the Apache License 2.0. The license of the speed data is less clear, so read [DATA_LICENSE.md](DATA_LICENSE.md) before commercial use.

## Function reference

| Name | What it does |
|:--|:--|
| `download` | Download one dataset once and check its hash. |
| `read_raw` | Speeds in mph as stored: one row per 5 minutes, one column per sensor, 0 for missing. |
| `clean` | Turn zeros into missing values and add empty rows for skipped clock times. |
| `split` | Last timestamp of the training and validation periods, in time order. |
| `hour_of_week_average` | Mean or median speed per sensor and hour of the week, from observations up to a given time. |
| `features` | Feature table per time and sensor, with nothing later than the forecast origin except the clock. |
| `linear_model`, `boosting_model` | The two learned baselines, as scikit-learn models. |
| `forecast` | Forecasts of every baseline for the test period, with the observed speeds. |
| `scores` | MAE, RMSE and MAPE on observed targets only. |
| `day_bootstrap` | 95% interval for the difference in MAE between two forecasts, from resampling whole days. |

## Documentation and related resources

- [DCRNN: the paper that introduced both datasets](https://arxiv.org/abs/1707.01926) and [its code](https://github.com/liyaguang/DCRNN)
- [Caltrans PeMS: the source of PEMS-BAY, with the station file](https://pems.dot.ca.gov/)
- [scikit-learn: histogram-based gradient boosting](https://scikit-learn.org/stable/modules/ensemble.html)
- [scikit-learn: cross-validation of time series data](https://scikit-learn.org/stable/modules/cross_validation.html)
- [TomTom Traffic Stats documentation](https://docs.tomtom.com/traffic-stats/documentation/product-information/introduction?utm_source=github&utm_medium=referral&utm_content=traffic-prediction-baselines)
- [awesome-traffic-data: where to get traffic, crash and flow data](https://github.com/lovedata1983-hash/awesome-traffic-data)
- [databricks-traffic-starter: free traffic samples as Delta tables, with a bundle and jobs](https://github.com/lovedata1983-hash/databricks-traffic-starter)
- [dbt-road-traffic: road traffic data as tested dbt models](https://github.com/lovedata1983-hash/dbt-road-traffic)
