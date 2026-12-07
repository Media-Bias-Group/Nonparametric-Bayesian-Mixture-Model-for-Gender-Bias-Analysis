"""Load observations into the per-year layout used by the sampler.

Every loader returns (data, labels, years):
  data    list of T arrays with the observed female quote shares of year t
  labels  list of T arrays with the series identifiers (same order as data)
  years   list of T year strings in increasing order
"""
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_panel(path):
    """Region (or country) x topic x year panel; series are labelled '<region>_T<topic>'."""
    df = pd.DataFrame(json.loads(Path(path).read_text(encoding='utf-8'))).sort_values('year')
    data, labels, years = [], [], []
    for year in sorted(df['year'].unique()):
        cells = (df[df['year'] == year].groupby(['country', 'topic_ID'])
                 .agg(sourcesFemaleShare=('sourcesFemaleShare', 'mean')).reset_index())
        cells = cells[cells['sourcesFemaleShare'].notna()].reset_index(drop=True)
        if len(cells) == 0:
            continue
        data.append(np.clip(cells['sourcesFemaleShare'].values.copy(), 0.001, 0.999))
        labels.append((cells['country'].astype(str) + '_T' + cells['topic_ID'].astype(str)).values)
        years.append(str(year))
    return data, labels, years


def load_simulated(path):
    """Simulated dataset (columns year, series_id, female_share); the true allocations are ignored."""
    with Path(path).open(newline='') as f:
        rows = list(csv.DictReader(f))
    data, labels, years = [], [], sorted({int(r['year']) for r in rows})
    for year in years:
        block = sorted((r for r in rows if int(r['year']) == year), key=lambda r: r['series_id'])
        values = np.array([float(r['female_share']) for r in block])
        identifiers = np.array([r['series_id'] for r in block])
        if len(set(identifiers)) != len(identifiers):
            raise ValueError(f'Duplicate series in {year}')
        if not np.isfinite(values).all() or not ((values > 0) & (values < 1)).all():
            raise ValueError('Beta observations must lie strictly inside (0, 1)')
        data.append(values)
        labels.append(identifiers)
    return data, labels, [str(y) for y in years]


def load_data(path):
    return load_simulated(path) if Path(path).suffix == '.csv' else load_panel(path)
