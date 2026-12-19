"""Finite Poisson-arrival simulator with shared, reusable workloads."""

import argparse
import csv
import json
import math
from pathlib import Path
import random
from statistics import mean
import tomllib

from config.settings import (POLICY_KWARGS, add_sim_config_argument, sim_check_workload,
                             sim_config_values, sim_scheduler_kwargs, sim_trace_group)
from sim.baseline_data import BIO_SETTINGS, ROOT, load_plan_latencies
from sim.load import Job, Policy, load_e2e_traces, percentile, service_times
from sim.run import _resolve_pairs, _resolve_trace_paths, _scheduler_kwargs


METHODS = {
    'seqoflow:fcfs': ('seqoflow', 'fcfs'),
    'seqoflow:srtf': ('seqoflow', 'srtf'),
    'seqoflow:mlfq': ('seqoflow', 'mlfq'),
    'seqoflow:pdb': ('seqoflow', 'pdb'),
    'pd:srtf': ('pd', 'srtf'),
    'pu:srtf': ('pu', 'srtf'),
    'lotus:fcfs': ('lotus', 'fcfs'),
    'eddies:fcfs': ('eddies', 'fcfs'),
}
SUFFIX = {'seqoflow': '', 'pd': '_pd', 'pu': '_pu'}
FIELDS = ('dataset', 'setting', 'method', 'arrival_rate_qps', 'seed', 'tasks',
          'mean_service_seconds', 'offered_load_percent', 'p50_jct', 'p99_jct')


def make_workload(rate, count, seed, dataset, setting, n_plans=9, high_fraction=0.2):
    """Draw plan IDs and repeats independently of the arrival process."""
    if not math.isfinite(rate) or rate <= 0 or count < 1 or n_plans < 1:
        raise ValueError('arrival rate, task count, and n_plans must be positive')
    if not math.isfinite(high_fraction) or not 0 <= high_fraction <= 1:
        raise ValueError('high_fraction must be between 0 and 1')
    arrivals = random.Random(seed)
    plans = random.Random(seed + 1)
    repeats = random.Random(seed + 2)
    priorities = random.Random(seed + 3)
    now = 0.0
    tasks = []
    for _ in range(count):
        now += arrivals.expovariate(rate)
        tasks.append({'arrival': now, 'plan': plans.randrange(n_plans),
                      'repeat_draw': repeats.random(),
                      'high_priority': priorities.random() < high_fraction})
    return {'dataset': dataset, 'setting': setting, 'arrival_rate_qps': rate,
            'seed': seed, 'n_plans': n_plans, 'tasks': tasks}


def check_workload(workload, dataset, setting, rate, count, seed, n_plans=None):
    expected_plans = n_plans if n_plans is not None else workload.get('n_plans', 9)
    if (workload.get('dataset') != dataset or workload.get('setting') != setting
            or workload.get('arrival_rate_qps') != rate
            or workload.get('seed') != seed or len(workload.get('tasks', [])) != count
            or ('n_plans' in workload and workload['n_plans'] != expected_plans)):
        raise ValueError('saved workload does not match requested dataset, setting, rate, seed, task count, or n_plans')
    previous = -math.inf
    for task in workload['tasks']:
        arrival, plan, draw = task['arrival'], task['plan'], task['repeat_draw']
        if (not isinstance(arrival, (int, float)) or not math.isfinite(arrival)
                or arrival < previous or arrival < 0
                or not isinstance(plan, int) or not 0 <= plan < expected_plans
                or not isinstance(draw, (int, float)) or not 0 <= draw < 1
                or not isinstance(task.get('high_priority'), bool)):
            raise ValueError('saved workload has invalid task arrivals or selections')
        previous = arrival


def load_pools(dataset, setting, method):
    """Return nine plan pools; baseline runs are whole-job service times."""
    workload, _ = METHODS[method]
    if workload in ('lotus', 'eddies'):
        samples = load_plan_latencies(workload, setting, dataset)
        return [[[{'exec': latency}] for latency in samples[plan]]
                for plan in range(9)]

    directory = ROOT / 'sim/traces' / ('biodex' if dataset == 'bio' else dataset)
    pools = []
    for plan in range(9):
        paths = (sorted(directory.glob(f't{plan}_run*_{setting}{SUFFIX[workload]}.json'))
                 if dataset == 'bio' else [directory / f't{plan}{SUFFIX[workload]}.json'])
        if not paths or any(not path.is_file() for path in paths):
            raise ValueError(f'missing {method} trace for t{plan} in {directory}')
        pools.append([json.loads(path.read_text()) for path in paths])
    return pools


def simulate_finite(pools, scheduler, workload, policy_kwargs=None):
    """Simulate the supplied arrivals and drain the single worker."""
    if scheduler not in ('fcfs', 'srtf', 'mlfq', 'pdb') or not pools or any(not p for p in pools):
        raise ValueError('invalid scheduler or incomplete trace pools')
    traces = [trace for pool in pools for trace in pool]
    durations = service_times(traces, include_profiling=True)
    offsets = []
    index = 0
    for pool in pools:
        offsets.append(index)
        index += len(pool)
    policy = Policy(scheduler, traces, durations,
                    **(policy_kwargs or {'alpha': 0.1, 'srtf_smoothing': 0.2}))
    tasks = workload['tasks']
    for task in tasks:
        if not 0 <= task['plan'] < len(pools):
            raise ValueError(f"task plan {task['plan']} out of range for {len(pools)} pools")
    arrivals = 0
    completed = {}
    active = None
    next_finish = math.inf
    next_boost = policy.boost_interval if scheduler == 'mlfq' else math.inf
    next_pdb_admission = math.inf
    now = 0.0

    while len(completed) < len(tasks):
        next_arrival = tasks[arrivals]['arrival'] if arrivals < len(tasks) else math.inf
        event_time = min(next_arrival, next_finish, next_boost, next_pdb_admission)
        if not math.isfinite(event_time):
            raise RuntimeError('unfinished tasks with no future simulator event')
        elapsed = event_time - now
        if active is not None:
            active.served += elapsed
            active.step_remaining = max(0.0, active.step_remaining - elapsed)
            if scheduler == 'mlfq':
                active.quantum_used += elapsed
            policy.account_service(active, elapsed)
        now = event_time

        if next_finish == now:
            step_finished = active.step_remaining <= 1e-9
            quantum_expired = (scheduler == 'mlfq' and
                               active.quantum_used >= policy.quanta[active.level] - 1e-9)
            if step_finished:
                active.step += 1
            if active.step == len(durations[active.trace_id]):
                completed[active.qid] = now - active.arrival
                policy.on_pdb_completion(active, now)
                if scheduler == 'pdb' and policy.high_pending and math.isinf(next_pdb_admission):
                    interval = policy.pdb_admission_interval
                    next_pdb_admission = (math.floor(now / interval) + 1) * interval
            else:
                if step_finished:
                    active.step_remaining = durations[active.trace_id][active.step]
                policy.after_run(active, False, quantum_expired)
            active = None
            next_finish = math.inf

        if next_boost == now:
            policy.boost()
            if active is not None:
                active.level = 0
                active.quantum_used = 0.0
                policy.add(active)
                active = None
                next_finish = math.inf
            next_boost += policy.boost_interval

        if next_pdb_admission == now:
            if policy.admit_pdb_batch(now, active):
                active = None
                next_finish = math.inf
            next_pdb_admission = (next_pdb_admission + policy.pdb_admission_interval
                                  if policy.high_pending else math.inf)

        if next_arrival == now:
            task = tasks[arrivals]
            plan = task['plan']
            trace_id = offsets[plan] + int(task['repeat_draw'] * len(pools[plan]))
            job = Job(arrivals, trace_id, now, True,
                      task['high_priority'] if scheduler == 'pdb' else False,
                      step_remaining=durations[trace_id][0])
            policy.add(job)
            if scheduler == 'pdb' and job.high and math.isinf(next_pdb_admission):
                interval = policy.pdb_admission_interval
                next_pdb_admission = (math.floor(now / interval) + 1) * interval
            arrivals += 1
            if scheduler == 'mlfq' and active is not None and active.level > 0:
                policy.add(active, front=True)
                active = None
                next_finish = math.inf

        if active is None:
            active = policy.pick(now)
            if active is not None:
                policy.on_dispatch(active, now)
                run_for = active.step_remaining
                if scheduler == 'mlfq':
                    run_for = min(run_for, policy.quanta[active.level] - active.quantum_used)
                next_finish = now + run_for

    jcts = [completed[i] for i in range(len(tasks))]
    average = mean(map(sum, durations))
    service_kind = ('step_e2e' if all('step_e2e' in s for t in traces for s in t)
                    else 'exec+prf')
    return {'scheduler': scheduler, 'tasks': len(tasks),
            'arrival_rate_qps': workload['arrival_rate_qps'],
            'mean_service_seconds': average,
            'service_time': service_kind,
            'offered_load_percent': 100 * workload['arrival_rate_qps'] * average,
            'completion_time': now, 'jcts': jcts,
            'mean_jct': mean(jcts),
            'p50_jct': percentile(jcts, 50),
            'p95_jct': percentile(jcts, 95),
            'p99_jct': percentile(jcts, 99)}


def run_from_toml(cfg, args, parser):
    """Run finite-arrival simulations from a standalone simulator TOML with [traces]."""
    trace_cfg = cfg.get('traces') or {}
    sim_cfg = cfg.get('simulation') or {}
    finite_cfg = cfg.get('finite') or {}
    sched_all = _scheduler_kwargs(cfg.get('scheduler') or {})
    high_fraction = float(sched_all.get('pdb_high_priority_fraction', 0.2))
    policy_kwargs = {k: v for k, v in sched_all.items() if k in POLICY_KWARGS}

    pairs_cfg = dict(sim_cfg)
    if 'pairs' in finite_cfg or 'schedulers' in finite_cfg:
        pairs_cfg['pairs'] = finite_cfg.get('pairs') or []
        pairs_cfg['schedulers'] = finite_cfg.get('schedulers') or []
    try:
        pairs = _resolve_pairs(trace_cfg, pairs_cfg)
    except ValueError as exc:
        parser.error(str(exc))

    arrival_rates = (args.arrival_rates if args.arrival_rates is not None
                     else (finite_cfg.get('arrival_rates') or sim_cfg.get('arrival_rates') or []))
    arrival_rates = [float(r) for r in arrival_rates]
    if not arrival_rates:
        parser.error('Provide --arrival-rates or set [finite] arrival_rates in TOML')

    tasks = args.tasks if args.tasks is not None else int(finite_cfg.get('tasks', 200))
    seeds = (args.seeds if args.seeds is not None
             else [int(s) for s in (finite_cfg.get('seeds') or sim_cfg.get('seeds') or [47])])

    if (tasks < 1 or any(not math.isfinite(r) or r <= 0 for r in arrival_rates)
            or len(set(arrival_rates)) != len(arrival_rates)
            or len(set(seeds)) != len(seeds)):
        parser.error('tasks and arrival_rates must be positive; rates and seeds must be unique')

    if args.output_dir is not None:
        output = args.output_dir
    else:
        output = Path(finite_cfg.get('output_dir') or 'sim/results/finite_custom')
        if not output.is_absolute():
            output = ROOT / output

    workload_dir = args.workload_dir or output / 'workloads'
    raw_dir = output / 'raw'
    workload_dir.mkdir(parents=True, exist_ok=True)
    if not args.generate_only:
        raw_dir.mkdir(parents=True, exist_ok=True)

    needed_workloads = dict.fromkeys(w for w, _ in pairs)
    pools = {}
    try:
        for w in needed_workloads:
            paths = _resolve_trace_paths(trace_cfg[w])
            traces = load_e2e_traces(paths)
            pools[w] = [[trace] for trace in traces]
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        parser.error(str(exc))

    pool_counts = {w: len(p) for w, p in pools.items()}
    if len(set(pool_counts.values())) != 1:
        parser.error(f'All selected workloads must have the same number of traces for shared arrivals; got {pool_counts}')
    n_plans = next(iter(pool_counts.values()))

    dataset = str(finite_cfg.get('dataset', 'custom'))
    setting = str(finite_cfg.get('setting', f'{n_plans}plans'))
    summary = output / 'latency_summary.csv'

    def row_key(row):
        return (row['dataset'], row['setting'], row['method'],
                float(row['arrival_rate_qps']), int(row['seed']), int(row['tasks']))

    rows = {}
    if not args.generate_only and summary.exists():
        with summary.open(newline='') as stream:
            for row in csv.DictReader(stream):
                rows[row_key(row)] = {field: row[field] for field in FIELDS}

    methods = [(f'{w}:{s}', w, s) for w, s in pairs]
    for rate in sorted(arrival_rates):
        for seed in seeds:
            pending = []
            if not args.generate_only:
                for method, w, s in methods:
                    result_path = raw_dir / f'{method.replace(":", "_")}_rate_{rate:g}_seed_{seed}.json'
                    if result_path.exists():
                        result = json.loads(result_path.read_text())
                        rows[row_key(result)] = {field: result[field] for field in FIELDS}
                        print(f'Skipping {method} rate={rate:g} seed={seed}: result exists', flush=True)
                    else:
                        pending.append((method, w, s, result_path))
                if not pending:
                    continue
            workload_path = workload_dir / f'rate_{rate:g}_seed_{seed}_n_{tasks}.json'
            if workload_path.exists():
                workload = json.loads(workload_path.read_text())
            else:
                workload = make_workload(rate, tasks, seed, dataset, setting,
                                         n_plans=n_plans, high_fraction=high_fraction)
                workload_path.write_text(json.dumps(workload) + '\n')
            check_workload(workload, dataset, setting, rate, tasks, seed, n_plans=n_plans)
            if args.generate_only:
                print(f'Saved {workload_path}')
                continue
            for method, w, s, result_path in pending:
                result = simulate_finite(pools[w], s, workload, policy_kwargs)
                result.update(dataset=dataset, setting=setting, method=method,
                              seed=seed, workload_file=str(workload_path))
                result_path.write_text(json.dumps(result) + '\n')
                rows[row_key(result)] = {field: result[field] for field in FIELDS}
                print(f'{method:16s} rate={rate:g} seed={seed} '
                      f'mean={result["mean_jct"]:.3f}s p50={result["p50_jct"]:.3f}s '
                      f'p99={result["p99_jct"]:.3f}s', flush=True)
    if args.generate_only:
        return
    with summary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(row for _, row in sorted(rows.items()))
    print(f'Saved {len(rows)} results to {summary}')


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--config', type=Path, default=None)
    known, _ = pre.parse_known_args()
    standalone_cfg = None
    if known.config is not None and known.config.is_file():
        loaded = tomllib.loads(known.config.read_text(encoding='utf-8'))
        if 'traces' in loaded:
            standalone_cfg = loaded

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('bio', 'legal', 'patent'), default='bio')
    parser.add_argument('--a', default='0.2', help='BioDEX selectivity setting')
    parser.add_argument('--b', default='h', help='BioDEX profile setting')
    parser.add_argument('--arrival-rates', type=float, nargs='+', default=None,
                        help='Poisson arrival rates in queries per second')
    parser.add_argument('--tasks', type=int, default=None if standalone_cfg is not None else 200)
    parser.add_argument('--seeds', type=int, nargs='+', default=None if standalone_cfg is not None else (47,))
    parser.add_argument('--methods', nargs='+', choices=tuple(METHODS), default=tuple(METHODS))
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--workload-dir', type=Path,
                        help='Read or save reusable workload JSON files here')
    parser.add_argument('--generate-only', action='store_true',
                        help='Save workload JSON files without running methods')
    add_sim_config_argument(parser)

    if standalone_cfg is not None:
        args = parser.parse_args()
        run_from_toml(standalone_cfg, args, parser)
        return

    values = sim_config_values()
    sim_check_workload(parser, values, datasets=('bio', 'legal', 'patent'))
    a, b = sim_trace_group(values, '0.2', 'h')
    parser.set_defaults(a=a, b=b, dataset=values.get('workload', {}).get('dataset', 'bio'))
    sched = sim_scheduler_kwargs(values, {'alpha': 0.1, 'srtf_smoothing': 0.2})
    policy_kwargs = {k: v for k, v in sched.items() if k in POLICY_KWARGS}
    args = parser.parse_args()
    if not args.arrival_rates:
        parser.error('--arrival-rates is required')
    setting = f'{args.a}_{args.b}' if args.dataset == 'bio' else args.dataset
    if args.dataset == 'bio' and setting not in BIO_SETTINGS:
        parser.error(f'BioDEX setting must be one of {BIO_SETTINGS}')
    if (args.tasks < 1 or any(not math.isfinite(r) or r <= 0 for r in args.arrival_rates)
            or len(set(args.arrival_rates)) != len(args.arrival_rates)
            or len(set(args.seeds)) != len(args.seeds)
            or len(set(args.methods)) != len(args.methods)):
        parser.error('tasks and rates must be positive; rates, seeds, and methods must be unique')
    output = args.output_dir or ROOT / 'sim/results/finite_arrivals' / args.dataset / setting
    workload_dir = args.workload_dir or output / 'workloads'
    raw_dir = output / 'raw'
    pools = {}
    workload_dir.mkdir(parents=True, exist_ok=True)
    if not args.generate_only:
        raw_dir.mkdir(parents=True, exist_ok=True)
    summary = output / 'latency_summary.csv'

    def row_key(row):
        return (row['dataset'], row['setting'], row['method'],
                float(row['arrival_rate_qps']), int(row['seed']), int(row['tasks']))

    rows = {}
    if not args.generate_only and summary.exists():
        with summary.open(newline='') as stream:
            for row in csv.DictReader(stream):
                rows[row_key(row)] = {field: row[field] for field in FIELDS}
    for rate in sorted(args.arrival_rates):
        for seed in args.seeds:
            pending = []
            if not args.generate_only:
                for method in args.methods:
                    result_path = raw_dir / f'{method.replace(":", "_")}_rate_{rate:g}_seed_{seed}.json'
                    if result_path.exists():
                        result = json.loads(result_path.read_text())
                        rows[row_key(result)] = {field: result[field] for field in FIELDS}
                        print(f'Skipping {method} rate={rate:g} seed={seed}: result exists', flush=True)
                    else:
                        pending.append((method, result_path))
                if not pending:
                    continue
            workload_path = workload_dir / f'rate_{rate:g}_seed_{seed}_n_{args.tasks}.json'
            if workload_path.exists():
                workload = json.loads(workload_path.read_text())
            else:
                workload = make_workload(rate, args.tasks, seed, args.dataset, setting)
                workload_path.write_text(json.dumps(workload) + '\n')
            check_workload(workload, args.dataset, setting, rate, args.tasks, seed)
            if args.generate_only:
                print(f'Saved {workload_path}')
                continue
            for method, result_path in pending:
                if method not in pools:
                    try:
                        pools[method] = load_pools(args.dataset, setting, method)
                        service_times([trace for pool in pools[method] for trace in pool], True)
                    except (ValueError, OSError, json.JSONDecodeError) as exc:
                        parser.error(str(exc))
                result = simulate_finite(pools[method], METHODS[method][1], workload, policy_kwargs)
                result.update(dataset=args.dataset, setting=setting, method=method,
                              seed=seed, workload_file=str(workload_path))
                result_path.write_text(json.dumps(result) + '\n')
                rows[row_key(result)] = {field: result[field] for field in FIELDS}
                print(f'{method} rate={rate:g} seed={seed} '
                      f'p50={result["p50_jct"]:.3f}s p99={result["p99_jct"]:.3f}s', flush=True)
    if args.generate_only:
        return
    with summary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(row for _, row in sorted(rows.items()))
    print(f'Saved {len(rows)} results to {summary}')


if __name__ == '__main__':
    main()
