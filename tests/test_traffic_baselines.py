import numpy as np
import pandas as pd
import pytest

import traffic_baselines as tb


@pytest.fixture
def speeds():
  index = pd.date_range('2012-03-05', periods=21 * 288, freq=tb.STEP)   # three weeks from a Monday
  rng = np.random.default_rng(0)
  rush = np.where((index.hour >= 16) & (index.hour < 19) & (index.dayofweek < 5), 30.0, 62.0)
  return pd.DataFrame({name: rush + rng.normal(0, 2, len(index)) for name in ('a', 'b', 'c')}, index=index)


def test_zeros_become_missing_and_clock_becomes_regular(speeds):
  raw = speeds.copy()
  raw.iloc[10, 0] = 0
  raw = raw.drop(raw.index[100:112])   # the clock change in PEMS-BAY removes one hour
  cleaned = tb.clean(raw)
  assert np.isnan(cleaned.iloc[10, 0])
  assert len(cleaned) == len(speeds)
  assert cleaned.iloc[100:112].isna().all().all()


def test_split_is_chronological(speeds):
  train_end, validation_end = tb.split(speeds.index)
  assert speeds.index[0] < train_end < validation_end < speeds.index[-1]
  assert (speeds.index <= train_end).mean() == pytest.approx(0.7, abs=0.001)


def test_average_ignores_everything_after_the_cut(speeds):
  cut = speeds.index[14 * 288 - 1]
  changed = speeds.copy()
  changed.loc[changed.index > cut] = 5
  pd.testing.assert_frame_equal(tb.hour_of_week_average(speeds, cut), tb.hour_of_week_average(changed, cut))


def test_features_do_not_see_the_future(speeds):
  average = tb.hour_of_week_average(speeds, speeds.index[2000])
  origin = 3000
  changed = speeds.copy()
  changed.iloc[origin + 1:] = 5
  names, before = tb.features(speeds, average, 3)
  _, after = tb.features(changed, average, 3)
  np.testing.assert_array_equal(before[origin], after[origin])
  assert names[0] == 'speed_0_min_ago'
  np.testing.assert_allclose(before[origin, :, 0], speeds.iloc[origin], rtol=1e-6)


def test_gap_uses_the_last_reading_and_counts_its_age(speeds):
  gap = speeds.copy()
  gap.iloc[500:506, 0] = np.nan
  names, x = tb.features(gap, tb.hour_of_week_average(gap, gap.index[-1]), 3)
  assert x[505, 0, 0] == pytest.approx(speeds.iloc[499, 0], rel=1e-6)
  assert x[505, 0, names.index('steps_since_reading')] == 6
  assert x[506, 0, names.index('steps_since_reading')] == 0


def test_scores_skip_missing_targets():
  result = tb.scores(np.array([[50.0, 60.0, 10.0]]), np.array([[40.0, 60.0, np.nan]]))
  assert result == {'mae': 5.0, 'rmse': pytest.approx(50 ** 0.5), 'mape': 12.5, 'n': 2}


def test_forecast_beats_last_value_on_a_daily_pattern(speeds):
  result, truth, times = tb.forecast(speeds, 12, train_rows=10_000)
  assert len(times) == len(truth) == len(result['Last value'])
  np.testing.assert_allclose(result['Same time last week'][0], speeds.loc[times[0] + 12 * tb.STEP - pd.Timedelta(days=7)], rtol=1e-6)
  mae = {model: tb.scores(prediction, truth)['mae'] for model, prediction in result.items()}
  assert mae['Gradient boosting, absolute loss'] < mae['Last value']


def test_day_bootstrap_is_around_the_gap():
  times = pd.date_range('2012-06-01', periods=10 * 288, freq=tb.STEP)
  a, b = np.full((len(times), 2), 4.0), np.full((len(times), 2), -3.0)
  low, high = tb.day_bootstrap(a, b, times, rounds=50)
  assert low == pytest.approx(1) and high == pytest.approx(1)


def test_median_is_not_moved_by_one_jam(speeds):
  jam = speeds.copy()
  jam.iloc[288:300, 0] = 5
  until = speeds.index[-1]
  shift = {s: (tb.hour_of_week_average(speeds, until, s) - tb.hour_of_week_average(jam, until, s)).abs().max().max() for s in ('mean', 'median')}
  assert shift['mean'] > 10 > shift['median']
