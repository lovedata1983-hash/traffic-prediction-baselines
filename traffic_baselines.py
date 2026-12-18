"""Simple baselines for traffic speed forecasting on METR-LA and PEMS-BAY, with a split and a score you can trust."""
import hashlib
import pathlib
import urllib.request

import h5py
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Copies on the Hugging Face Hub, pinned to one revision and checked by hash. See DATA_LICENSE.md.
HUB = 'https://huggingface.co/datasets/jimmygao3218'
DATASETS = {
  'metr-la': (f'{HUB}/METRLA/resolve/ec9772c0e8dd48b3470a6381dff1888257a9ffe4/metr-la.h5',
              '64784b76d6fb8ec9bff4b6decafb354da2bb37840468fdccee5044e511277c05'),
  'pems-bay': (f'{HUB}/PEMSBAY/resolve/c858397fb381d82c3d55ad0a81beb51a9bb9bdaa/PEMS-BAY.h5',
               '65d69fb0a2323dba9867179eb7af47c8b814186bc459ff0a4937d21614153c8f'),
}
STEP = pd.Timedelta(minutes=5)
LAGS = 12          # one hour of history
WEEK = 2016        # steps in a week
HORIZONS = {15: 3, 30: 6, 60: 12}   # minutes: steps


def download(name, folder='data/raw'):
  """Download one dataset once and check its hash."""
  url, sha256 = DATASETS[name]
  path = pathlib.Path(folder) / f'{name}.h5'
  if not path.exists():
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix('.part')
    urllib.request.urlretrieve(url, part)
    part.replace(path)
  if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
    raise ValueError(f'{path} is not the expected file. Delete it and run again.')
  return path


def read_raw(path):
  """Speeds in mph as stored: one row per 5 minutes, one column per sensor, 0 where the detector sent nothing."""
  with h5py.File(path) as store:
    group = store[next(iter(store))]
    sensors = [s.decode() if isinstance(s, bytes) else str(s) for s in group['axis0'][:]]
    return pd.DataFrame(group['block0_values'][:], index=pd.to_datetime(group['axis1'][:]), columns=sensors)


def clean(raw):
  """Zeros become missing. Skipped clock times become empty rows, so row numbers and clock times always match."""
  speeds = raw.where(raw > 0)
  return speeds.reindex(pd.date_range(speeds.index[0], speeds.index[-1], freq=STEP))


def split(index, train=0.7, validation=0.1):
  """Last timestamp of training and of validation. Everything after that is the test period."""
  n = len(index)
  return index[round(n * train) - 1], index[round(n * (train + validation)) - 1]


def hour_of_week_average(speeds, until, statistic='mean'):
  """Mean (or 'median') speed per sensor and hour of the week, from observations up to `until`, for every row of `speeds`."""
  past = speeds[speeds.index <= until]
  table = past.groupby(past.index.day_of_week * 24 + past.index.hour).agg(statistic).reindex(range(168))
  table = table.fillna(past.agg(statistic))
  hours = speeds.index.day_of_week * 24 + speeds.index.hour
  return pd.DataFrame(table.to_numpy()[hours], index=speeds.index, columns=speeds.columns)


def features(speeds, average, steps):
  """One column per feature, one row per (time, sensor). Uses nothing later than the forecast origin except the clock."""
  known = speeds.ffill().fillna(average).to_numpy('float32')
  blank = speeds.isna().to_numpy()
  target_clock = speeds.index + steps * STEP
  names = [*(f'speed_{5 * i}_min_ago' for i in range(LAGS)), 'average_now', 'average_at_target', 'steps_since_reading', 'target_minute', 'target_weekday']
  x = np.full((*speeds.shape, len(names)), np.nan, dtype='float32')     # filled in place: the Bay Area table alone is 1.2 GB
  for i in range(LAGS):
    x[i:, :, i] = known[:len(known) - i]
  x[..., LAGS] = average
  x[:-steps, :, LAGS + 1] = average.to_numpy('float32')[steps:]
  x[0, :, LAGS + 2] = 0
  for row in range(1, len(x)):
    x[row, :, LAGS + 2] = (x[row - 1, :, LAGS + 2] + 1) * blank[row]
  x[..., LAGS + 3] = (target_clock.hour * 60 + target_clock.minute).to_numpy('float32')[:, None]
  x[..., LAGS + 4] = target_clock.day_of_week.to_numpy('float32')[:, None]
  return names, x


def linear_model():
  return make_pipeline(StandardScaler(), Ridge(alpha=1.0))


def boosting_model(loss='absolute_error', seed=0):
  return HistGradientBoostingRegressor(loss=loss, learning_rate=0.1, max_iter=300, max_leaf_nodes=63, min_samples_leaf=200,
                                       early_stopping=True, n_iter_no_change=15, random_state=seed)


def sample_rows(mask, size, seed=0):
  """Random (time, sensor) positions where `mask` is true."""
  rows = np.flatnonzero(mask)
  if len(rows) > size:
    rows = np.sort(np.random.default_rng(seed).choice(rows, size, replace=False))
  return np.unravel_index(rows, mask.shape)


def forecast(speeds, steps, train_rows=1_500_000, seed=0):
  """Forecasts of every baseline for every (time, sensor). Returns {model: array} plus the target array."""
  train_end, validation_end = split(speeds.index)
  average = hour_of_week_average(speeds, train_end)
  _, x = features(speeds, average, steps)
  target = speeds.shift(-steps).to_numpy()
  target_time = speeds.index + steps * STEP
  usable = ~np.isnan(target) & ~np.isnan(x).any(axis=-1)
  train = sample_rows(usable & (target_time <= train_end)[:, None], train_rows, seed)
  check = sample_rows(usable & ((speeds.index > train_end) & (target_time <= validation_end))[:, None], train_rows // 5, seed)
  test = speeds.index > validation_end
  result = {'Last value': x[test][..., 0], 'Same time last week': speeds.ffill().shift(WEEK - steps).to_numpy('float32')[test],
            'Hour-of-week average': average.shift(-steps).to_numpy()[test],
            'Hour-of-week median': hour_of_week_average(speeds, train_end, 'median').shift(-steps).to_numpy()[test]}
  train_x, check_x, flat = x[train], x[check], np.nan_to_num(x[test].reshape(-1, x.shape[-1]))
  del x
  result['Linear model'] = linear_model().fit(train_x.astype('float64'), target[train]).predict(flat).reshape(test.sum(), -1)
  for name, loss in (('Gradient boosting, squared loss', 'squared_error'), ('Gradient boosting, absolute loss', 'absolute_error')):
    model = boosting_model(loss, seed).fit(train_x, target[train], X_val=check_x, y_val=target[check])
    result[name] = model.predict(flat).reshape(test.sum(), -1)
  return result, target[test], speeds.index[test]


def scores(prediction, truth):
  """MAE and RMSE in mph and MAPE in percent, over observed targets only."""
  seen = ~np.isnan(truth)
  error, actual = prediction[seen] - truth[seen], truth[seen]
  moving = actual > 0
  return {'mae': np.abs(error).mean(), 'rmse': np.sqrt((error ** 2).mean()), 'mape': 100 * np.abs(error[moving] / actual[moving]).mean(), 'n': int(seen.sum())}


def day_bootstrap(error_a, error_b, times, rounds=2000, seed=0):
  """95% interval for mean(|a|) - mean(|b|), resampling whole days because errors on one day move together."""
  days = pd.factorize(pd.Series(times).dt.date)[0]
  seen = ~np.isnan(error_a)
  gap = np.where(seen, np.abs(error_a) - np.abs(error_b), 0).sum(axis=1)
  total = np.bincount(days, gap)
  count = np.bincount(days, seen.sum(axis=1))
  pick = np.random.default_rng(seed).integers(0, len(total), (rounds, len(total)))
  return np.percentile(total[pick].sum(axis=1) / count[pick].sum(axis=1), [2.5, 97.5])
