"""Fit the AR1-DP Beta mixture with several independent, resumable chains.

    python -m model.run_model --config model/config.json \
        --data data/data.json --out-dir results/chains/production

Each chain runs in its own process and writes <out-dir>/chain_<seed>/:
  posterior.pkl   retained draws, scalar diagnostic traces, acceptance rates, timing
  checkpoint.pkl  full sampler and RNG state; an interrupted chain resumes from it
  timing.json     run time per phase and per block of 1,000 iterations
"""
import argparse
import json
import os
import pickle
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from model.ar1dp_model import BetaBase, estimate_prior_hyperparams
from model.data import load_data
from model.monitoring import TrendPlan, coclustering_pairs, metrics
from model.sampler import MarginalizedMixture
from model.utils import ROOT, atomic_json, atomic_pickle, hardware

SETTINGS = ['J', 'M', 'psi', 'n_iter', 'burnin', 'thin', 'diagnostic_every', 'checkpoint_every',
            'mh_steps_theta', 'save_trends', 'seed']
SINGLE_THREAD = dict(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')


def _acceptance_counts(model):
    b = model.base_dist
    return dict(m_accept=np.array(b._accepts_m), m_total=np.array(b._total_m),
                p_accept=np.array(b._accepts_logphi), p_total=np.array(b._total_logphi),
                e_accept=model._mh_accepts, e_total=model._mh_total,
                coordinate_accepts=model._coordinate_accepts.copy(),
                coordinate_totals=model._coordinate_totals.copy())


def _acceptance_rates(model, start):
    def rate(accept, total):
        return np.divide(accept, total, out=np.full(len(total), np.nan), where=total > 0).tolist()
    now = _acceptance_counts(model)
    return dict(
        mean=rate(now['m_accept'] - start['m_accept'], now['m_total'] - start['m_total']),
        log_precision=rate(now['p_accept'] - start['p_accept'], now['p_total'] - start['p_total']),
        epsilon=(now['e_accept'] - start['e_accept']) / max(1, now['e_total'] - start['e_total']),
        epsilon_by_coordinate=((now['coordinate_accepts'] - start['coordinate_accepts'])
                               / np.maximum(1, now['coordinate_totals'] - start['coordinate_totals'])).tolist(),
        epsilon_proposal_scales=model.weight_proposal_scales().tolist(),
        scope='after warm-up; missing component rates mean no proposals')


def run_chain(data, labels, years, config, out, workers=1):
    """Run (or resume) one chain and return the content of posterior.pkl."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if not 0 < config['burnin'] < config['n_iter'] or any(
            config[k] < 1 for k in ['thin', 'diagnostic_every', 'checkpoint_every']):
        raise ValueError('Invalid sampling schedule')
    started = time.perf_counter()
    prior = estimate_prior_hyperparams(data)
    identity = dict(config={k: config[k] for k in SETTINGS}, prior=prior)
    if (out / 'posterior.pkl').exists():
        with (out / 'posterior.pkl').open('rb') as f:
            old = pickle.load(f)
        if old['identity'] != identity:
            raise ValueError(f'{out} holds a chain with different settings')
        return old

    checkpoint = out / 'checkpoint.pkl'
    if checkpoint.exists():
        with checkpoint.open('rb') as f:
            state = pickle.load(f)
        if state['identity'] != identity:
            raise ValueError(f'{checkpoint} belongs to a chain with different settings')
        model, results, trace, timing = state['model'], state['results'], state['trace'], state['timing']
        start, acceptance_start = state['next_iteration'], state['acceptance_start']
        block_start, block_phase, block_s = state['pending_block']
        np.random.set_state(state['rng'])
    else:
        np.random.seed(config['seed'])
        model = MarginalizedMixture(J=config['J'], M=config['M'], psi=config['psi'],
                                    base_dist=BetaBase(J=config['J'], **prior),
                                    mh_steps_theta=config['mh_steps_theta'])
        model.initialize(data)
        model.sample_allocations(data)
        results = dict(s=[], w=[], theta=[], epsilon=[], data=data)
        trace = dict(iteration=[], warmup=[], values=[])
        timing = dict(initialization_s=time.perf_counter() - started, warmup_s=0., sampling_s=0.,
                      diagnostic_collection_s=0., checkpoint_s=0., blocks=[], execution_segments=[])
        start, acceptance_start = 0, None
        block_start, block_phase, block_s = 0, 'warmup', 0.

    timing['execution_segments'].append(dict(start_iteration=start, concurrent_worker_limit=workers,
                                             hardware=hardware()))
    pairs = coclustering_pairs(len(data[0]))
    trend_plan = TrendPlan(labels, years) if config['save_trends'] else None

    for it in range(start, config['n_iter']):
        warmup = it < config['burnin']
        phase = 'warmup' if warmup else 'sampling'
        tick = time.perf_counter()
        model.step(data, burnin_phase=warmup)
        if it == config['burnin'] - 1:
            model.freeze_all_tuners()
            acceptance_start = _acceptance_counts(model)
        if not warmup and (it - config['burnin']) % config['thin'] == 0:
            results['s'].append([v.copy() for v in model.s])
            results['w'].append(model.w.copy())
            results['theta'].append({k: v.copy() for k, v in model.theta.items()})
            results['epsilon'].append(model.epsilon.copy())
        elapsed = time.perf_counter() - tick
        timing[phase + '_s'] += elapsed
        block_s += elapsed

        if (it + 1) % config['diagnostic_every'] == 0:
            tick = time.perf_counter()
            values = metrics(model, data, years, pairs)
            if trend_plan is not None:
                for name, value in trend_plan.evaluate(model.s, model.theta).items():
                    values['trend_' + name] = value
            trace['iteration'].append(it + 1)
            trace['warmup'].append(warmup)
            trace['values'].append(values)
            timing['diagnostic_collection_s'] += time.perf_counter() - tick

        if (it + 1) % 1000 == 0 or it + 1 in (config['burnin'], config['n_iter']):
            count = it + 1 - block_start
            timing['blocks'].append(dict(start=block_start, end=it + 1, phase=block_phase, iterations=count,
                                         elapsed_s=block_s, seconds_per_1000=block_s * 1000 / count))
            block_start, block_s = it + 1, 0.
            block_phase = 'sampling' if it + 1 >= config['burnin'] else 'warmup'

        if (it + 1) % config['checkpoint_every'] == 0 or it + 1 == config['n_iter']:
            tick = time.perf_counter()
            atomic_pickle(checkpoint, dict(identity=identity, model=model, results=results, trace=trace,
                                           timing=timing, next_iteration=it + 1, rng=np.random.get_state(),
                                           acceptance_start=acceptance_start,
                                           pending_block=(block_start, block_phase, block_s)))
            timing['checkpoint_s'] += time.perf_counter() - tick
            print(f"iteration {it + 1}/{config['n_iter']}; retained {len(results['theta'])}", flush=True)

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    timing['peak_process_rss_bytes'] = int(peak if sys.platform == 'darwin' else peak * 1024)
    timing['sampling_total_s'] = timing['warmup_s'] + timing['sampling_s']
    timing['execution_segments'][-1]['elapsed_before_final_output_s'] = time.perf_counter() - started
    posterior = dict(identity=identity, results=results, labels=labels, time_points=years, trace=trace,
                     timing=timing, acceptance=_acceptance_rates(model, acceptance_start),
                     posterior_iterations=list(range(config['burnin'] + 1, config['n_iter'] + 1, config['thin'])))
    tick = time.perf_counter()
    atomic_pickle(out / 'posterior.pkl', posterior)
    timing['final_output_s'] = time.perf_counter() - tick
    atomic_json(out / 'timing.json', timing)
    return posterior


def chain_command(config_path, data_path, seed, out, workers):
    return [sys.executable, '-u', '-m', 'model.run_model', 'chain', '--config', str(config_path),
            '--data', str(data_path), '--seed', str(seed), '--out-dir', str(out), '--workers', str(workers)]


def run_parallel(jobs, workers, poll_s=2):
    """Run chain jobs (dicts with 'name', 'command', 'directory') with at most `workers` at a time."""
    env = dict(os.environ, **SINGLE_THREAD)
    pending, active, failed = list(jobs), {}, []
    while pending or active:
        while pending and len(active) < workers:
            job = pending.pop(0)
            Path(job['directory']).mkdir(parents=True, exist_ok=True)
            log = (Path(job['directory']) / 'run.log').open('a')
            active[job['name']] = (subprocess.Popen(job['command'], stdout=log, stderr=subprocess.STDOUT,
                                                    env=env, cwd=ROOT), log)
        for name, (process, log) in list(active.items()):
            if process.poll() is not None:
                log.close()
                del active[name]
                if process.returncode:
                    failed.append(name)
        if pending or active:
            time.sleep(poll_s)
    if failed:
        raise RuntimeError(f'Failed chains: {failed}; see their run.log')


def run_chains(config_path, data_path, out_dir, workers=None):
    """Fit one chain per seed listed in the configuration file."""
    config = json.loads(Path(config_path).read_text())
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    snapshot = out / 'config.json'
    if snapshot.exists() and json.loads(snapshot.read_text()) != config:
        raise ValueError(f'{out} was created with a different configuration')
    atomic_json(snapshot, config)
    workers = workers or config['workers']
    jobs = [dict(name=str(seed), directory=out / f'chain_{seed}',
                 command=chain_command(snapshot, Path(data_path).resolve(), seed, out / f'chain_{seed}', workers))
            for seed in config['seeds']]
    run_parallel(jobs, workers)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', nargs='?', choices=['chains', 'chain'], default='chains',
                        help="'chains': all seeds of the configuration in parallel; 'chain': one seed")
    parser.add_argument('--config', type=Path, default=ROOT / 'model/config.json')
    parser.add_argument('--data', type=Path, default=ROOT / 'data/data.json')
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'results/chains/production')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--workers', type=int)
    args = parser.parse_args()
    if args.action == 'chains':
        run_chains(args.config, args.data, args.out_dir, args.workers)
        return
    if args.seed is None:
        parser.error("'chain' requires --seed")
    config = dict(json.loads(args.config.read_text()), seed=args.seed)
    data, labels, years = load_data(args.data)
    run_chain(data, labels, years, config, args.out_dir, args.workers or 1)


if __name__ == '__main__':
    main()
