"""Measure what common evaluation mistakes do to the score, on METR-LA. Writes results/mistakes.csv."""
import pathlib

import numpy as np
import pandas as pd

import traffic_baselines as tb

ROWS = 1_500_000


def mae(prediction, truth):
  return tb.scores(prediction, truth)['mae']


def zeros_as_speed(raw):
  """Keep the zeros as if every car had stopped: in the averages, in the features and in the score."""
  rows = []
  for minutes, steps in tb.HORIZONS.items():
    honest, truth, _ = tb.forecast(tb.clean(raw), steps)
    naive, zero_truth, _ = tb.forecast(raw, steps)
    for model in honest:
      rows += [('zeros', minutes, model, 'zeros kept and scored as speeds', mae(naive[model], zero_truth)),
               ('zeros', minutes, model, 'zeros kept in the features, scored on real readings', mae(naive[model], truth)),
               ('zeros', minutes, model, 'zeros treated as missing', mae(honest[model], truth))]
  return rows


def future_in_training(speeds, minutes=60):
  """Two leaks, one at a time, with the same model and the same scored rows.

  First the split: training rows from the past, or random rows from the whole period. Then the hour-of-week average: from the training
  period, or from the whole period. The model is larger than in the benchmark (255 leaves, no early stopping), as a large model can use a leak.
  """
  steps = tb.HORIZONS[minutes]
  train_end, validation_end = tb.split(speeds.index)
  target = speeds.shift(-steps).to_numpy()
  target_time = speeds.index + steps * tb.STEP
  scored = (speeds.index > validation_end) & (np.random.default_rng(0).random(len(speeds)) < 0.2)   # one in five timestamps of the test period
  day = ((speeds.index - speeds.index[0]).total_seconds() / 86400).to_numpy('float32')[:, None, None]
  past, random_rows = target_time <= train_end, ~scored
  rows = []
  for average_from, until, plans in (('training period', train_end, (('past', past, False), ('past', past, True), ('random', random_rows, False), ('random', random_rows, True))),
                                     ('whole period', speeds.index[-1], (('past', past, False),))):
    average = tb.hour_of_week_average(speeds, until)
    rows.append(('average', minutes, 'Hour-of-week average', f'average from the {average_from}', mae(average.shift(-steps).to_numpy()[scored], target[scored])))
    _, x = tb.features(speeds, average, steps)
    usable = ~np.isnan(target) & ~np.isnan(x).any(axis=-1)
    for split, allowed, dated in plans:
      pick = tb.sample_rows(usable & allowed[:, None], ROWS)
      train, test = x[pick], np.nan_to_num(x[scored].reshape(-1, x.shape[-1]))
      if dated:
        train = np.hstack([train, day[pick[0], 0]])
        test = np.hstack([test, np.repeat(day[scored, 0], speeds.shape[1], axis=0)])
      model = tb.boosting_model().set_params(early_stopping=False, max_leaf_nodes=255, min_samples_leaf=20).fit(train, target[pick])
      rows.append(('split' if average_from == 'training period' else 'average', minutes, 'Gradient boosting' + (' with a date feature' if dated else ''),
                   f'{split} rows, average from the {average_from}', mae(model.predict(test).reshape(scored.sum(), -1), target[scored])))
  return rows


def future_interpolation(speeds, minutes=15):
  """Fill gaps with a straight line to the next reading. The line uses a reading from after the forecast origin."""
  steps = tb.HORIZONS[minutes]
  _, validation_end = tb.split(speeds.index)
  test = speeds.index > validation_end
  truth = speeds.shift(-steps).to_numpy()[test]
  in_gap = speeds.isna().to_numpy()[test]
  rows = []
  for label, filled in (('filled with the last reading', speeds.ffill()), ('filled by interpolation', speeds.interpolate(limit_direction='both'))):
    value = filled.to_numpy()[test]
    rows += [('interpolation', minutes, 'Last value', f'{label}, all forecasts', mae(value, truth)),
             ('interpolation', minutes, 'Last value', f'{label}, forecasts made inside a gap', mae(value[in_gap], truth[in_gap]))]
  rows.append(('interpolation', minutes, 'share of scored forecasts made inside a gap, percent', '', 100 * (in_gap & ~np.isnan(truth)).sum() / (~np.isnan(truth)).sum()))
  return rows


def averaged_horizons(speeds):
  """One number for 'the next hour' mixes easy and hard steps."""
  _, validation_end = tb.split(speeds.index)
  test = speeds.index > validation_end
  known = speeds.ffill().to_numpy()[test]
  by_step = [mae(known, speeds.shift(-step).to_numpy()[test]) for step in range(1, 13)]
  return [('horizon', 60, 'Last value', 'mean over the 12 steps up to 60 minutes', float(np.mean(by_step))), ('horizon', 60, 'Last value', 'at 60 minutes', by_step[-1])]


def main():
  raw = tb.read_raw(tb.download('metr-la'))
  speeds = tb.clean(raw)
  rows = averaged_horizons(speeds) + future_interpolation(speeds) + future_in_training(speeds) + zeros_as_speed(raw)
  table = pd.DataFrame(rows, columns=['test', 'minutes', 'model', 'setup', 'mae']).round(3)
  pathlib.Path('results').mkdir(exist_ok=True)
  table.to_csv('results/mistakes.csv', index=False)
  print(table.to_string(index=False))


if __name__ == '__main__':
  main()
