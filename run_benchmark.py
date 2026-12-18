"""Score the baselines at 15, 30 and 60 minutes on both datasets. Writes the tables in results/."""
import pathlib

import numpy as np
import pandas as pd

import traffic_baselines as tb

SLOW_MPH = 40


def long_gap_share(zero, steps=12):
  """Percent of the zeros that sit in gaps of one hour or more."""
  lengths = []
  for column in zero.to_numpy().T:
    edge = np.flatnonzero(np.diff(np.r_[0, column, 0]))
    lengths.append(edge[1::2] - edge[::2])
  lengths = np.concatenate(lengths)
  return 100 * lengths[lengths >= steps].sum() / lengths.sum()


def main():
  out = pathlib.Path('results')
  out.mkdir(exist_ok=True)
  table, slow, facts, pairs = [], [], [], []
  for name in tb.DATASETS:
    raw = tb.read_raw(tb.download(name))
    speeds = tb.clean(raw)
    train_end, validation_end = tb.split(speeds.index)
    facts.append({'dataset': name, 'sensors': raw.shape[1], 'first': raw.index[0], 'last': raw.index[-1], 'zero_pct': round(100 * (raw == 0).to_numpy().mean(), 4),
                  'steps_all_sensors_zero': int((raw == 0).all(axis=1).sum()), 'steps': len(raw), 'zeros_in_gaps_of_an_hour_pct': round(long_gap_share(raw == 0), 1),
                  'train_end': train_end, 'validation_end': validation_end})
    for minutes, steps in tb.HORIZONS.items():
      result, truth, times = tb.forecast(speeds, steps)
      for first, second in (('Hour-of-week average', 'Last value'), ('Hour-of-week average', 'Same time last week'), ('Linear model', 'Last value'),
                            ('Hour-of-week median', 'Hour-of-week average'), ('Hour-of-week median', 'Linear model'), ('Hour-of-week median', 'Last value'),
                            ('Hour-of-week median', 'Same time last week')):
        low, high = tb.day_bootstrap(result[first] - truth, result[second] - truth, times)
        gap = tb.scores(result[first], truth)['mae'] - tb.scores(result[second], truth)['mae']
        pairs.append({'dataset': name, 'minutes': minutes, 'first': first, 'second': second, 'mae_gap': gap, 'low': low, 'high': high})
      best = result['Gradient boosting, absolute loss'] - truth
      for model, prediction in result.items():
        low, high = tb.day_bootstrap(prediction - truth, best, times)
        table.append({'dataset': name, 'minutes': minutes, 'model': model, **tb.scores(prediction, truth), 'mae_gap_low': low, 'mae_gap_high': high})
        for label, part in (('under 40 mph', truth < SLOW_MPH), ('40 mph and over', truth >= SLOW_MPH)):
          slow.append({'dataset': name, 'minutes': minutes, 'model': model, 'actual_speed': label, 'share_pct': 100 * part.sum() / (truth > 0).sum(),
                       **tb.scores(prediction[part], truth[part])})
      print(pd.DataFrame(table[-len(result):]).round(2).to_string(index=False), flush=True)
  pd.DataFrame(table).round(4).to_csv(out / 'benchmark.csv', index=False)
  pd.DataFrame(slow).round(4).to_csv(out / 'slow_traffic.csv', index=False)
  pd.DataFrame(pairs).round(4).to_csv(out / 'pairs.csv', index=False)
  pd.DataFrame(facts).to_csv(out / 'datasets.csv', index=False)


if __name__ == '__main__':
  main()
