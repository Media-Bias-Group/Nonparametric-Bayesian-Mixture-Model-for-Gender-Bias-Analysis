"""Paths, file helpers and posterior loading shared by all parts of the repository."""
import json
import os
import pickle
import platform
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
RESULTS = ROOT / 'results'
CHAINS = RESULTS / 'chains'
PANEL = DATA / 'data.json'


def atomic_pickle(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as f:
        pickle.dump(value, f, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def load_posterior(path):
    """Load one chain (posterior.pkl) or pool all chains of a run directory.

    Pooled chains contribute equally: each is truncated to the shortest chain.
    """
    path = Path(path)
    if path.is_dir():
        files = sorted(path.glob('chain_*/posterior.pkl'))
        if not files:
            raise ValueError(f'No chain posteriors in {path}')
        chains = [load_posterior(p) for p in files]
        base = chains[0]
        n = min(len(o['results']['theta']) for o in chains)
        for o in chains:
            if (o['time_points'] != base['time_points'] or len(o['labels']) != len(base['labels'])
                    or any(not np.array_equal(a, b) for a, b in zip(o['labels'], base['labels']))
                    or any(not np.array_equal(a, b) for a, b in zip(o['results']['data'], base['results']['data']))):
                raise ValueError('Chains were fitted to different data')
        results = dict(data=base['results']['data'])
        for key in ['theta', 'w', 's', 'epsilon']:
            if all(key in o['results'] for o in chains):
                results[key] = [v for o in chains for v in o['results'][key][:n]]
        return dict(results=results, labels=base['labels'], time_points=base['time_points'],
                    sources=list(map(str, files)))
    with path.open('rb') as f:
        obj = pickle.load(f)
    if not all(key in obj for key in ['results', 'labels', 'time_points']):
        raise ValueError(f'{path} is not a posterior file')
    return obj


def hardware():
    try:
        ram = int(os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE'))
    except (ValueError, OSError):
        ram = None
    return dict(platform=platform.platform(), machine=platform.machine(),
                processor=platform.processor(), logical_cpus=os.cpu_count(),
                installed_ram_bytes=ram, python=sys.version,
                thread_limits={k: os.environ.get(k) for k in
                               ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']})
