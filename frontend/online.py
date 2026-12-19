import argparse
import json
import logging
import random
import threading
import time
from statistics import mean

from config.config import prepare_scan_config, set_active_plan_config
from config.randomize import (DEFAULT_RANDOM_SEED, get_batch_size, get_use_config,
                              randomize_op_config, set_batch_size, set_random_seed,
                              set_use_config)
from core.exec import Query, Scheduler
from config.settings import (add_config_argument, apply_settings, load_settings,
                             make_models, make_scheduler, plan_indices, trace_group)
from core.profiler import init_profiler
from core.runtime_dump import configure_build_dump
from frontend.build import HOME, _load_candidates, build_static, create_workspace
from opt.logic_op import Plan
from opt.serialize import load_plan

logger = logging.getLogger(__name__)

# Serving modes: adaptive SeqoFlow or fixed pd/pu plans without profiling.
MODES = ('seqoflow', 'pd', 'pu')
FIXED_PLANS = {'pd': '_1', 'pu': '_2'}  # data/<dataset>/handwritten/t<N><suffix>.json


def arrival_schedule(rate, n_queries, seed, plans):
    """[(arrival time in seconds from start, plan index)], drawn like sim.load."""
    arrivals_rng = random.Random(seed)
    plans_rng = random.Random(seed + 1)
    schedule, now = [], 0.0
    for _ in range(n_queries):
        now += arrivals_rng.expovariate(rate)
        schedule.append((now, plans[plans_rng.randrange(len(plans))]))
    return schedule


def online_workload(settings):
    """Return (dataset, plans, a, b); disables randomize for non-bio datasets."""
    workload = settings['workload']
    dataset, plans = workload['dataset'], plan_indices(settings)
    missing = [p for p in plans if not (HOME / 'data' / dataset / f't{p}.json').exists()]
    if missing:
        raise ValueError(f'workload.plans: no templates {missing} in data/{dataset}/')
    if dataset == 'bio':
        return (dataset, plans, *trace_group(settings))
    if workload['randomize']:
        logger.debug('workload.randomize, a and b apply to bio only; %s uses its real '
                       'costs and selectivities', dataset)
        workload['randomize'] = False
    return dataset, plans, None, None


def add_mode_argument(parser):
    parser.add_argument('--mode', choices=MODES, default='seqoflow',
                        help='seqoflow: adaptive plans (default); pd / pu: the fixed predicate '
                             'pushdown / semantic pull-up plan, without profiling. Every '
                             '[scheduler] policy works in every mode')


def plan_files(dataset, plans, mode):
    """Source plan file of each template in this mode."""
    folder = HOME / 'data' / dataset
    if mode in FIXED_PLANS:
        return [str(folder / 'handwritten' / f't{p}{FIXED_PLANS[mode]}.json') for p in plans]
    return [str(folder / f't{p}.json') for p in plans]


def prepare_plans(dataset, plans, mode):
    """Write the runnable plans; return plan index -> fresh candidates for one query."""
    if mode not in FIXED_PLANS:
        generated = build_static(dataset=dataset, idx=plans)
        return lambda p: _load_candidates(f't{p}', generated[f't{p}'])
    paths = {p: create_workspace(file, dataset)[1]
             for p, file in zip(plans, plan_files(dataset, plans, mode))}

    def load(p):
        plan = Plan(load_plan(paths[p]))
        plan.populate_props()
        return [plan]
    return load


def online_scheduler(settings, slm, mode):
    """Build the [scheduler] policy for this mode; fixed plans skip the profiler."""
    full_batch, profiling = settings['execution']['full_batch'], settings['profiling']
    if mode in FIXED_PLANS:
        return make_scheduler(settings['scheduler'], profile_enabled=False,
                              full_batch_execution=full_batch)
    init_profiler(model=slm, profile_budget=profiling['budget'])
    return make_scheduler(settings['scheduler'], full_batch_execution=full_batch,
                          fully_pipelined=profiling['pipelined'],
                          pipeline_profile_interval=profiling['interval'])


def configure_dump(dataset, plans, settings, rate, n_queries, llm, slm, mode, tag=None):
    """Name the operator dumps of an online run; fixed modes add their name to the tag."""
    fixed = mode in FIXED_PLANS
    profiling = settings['profiling']
    configure_build_dump(dataset, plan_files(dataset, plans, mode), settings['run']['seed'], rate,
                         n_queries, llm, None if fixed else slm,
                         mode='_'.join(filter(None, (tag, mode if fixed else None))) or None,
                         full_batch_execution=settings['execution']['full_batch'],
                         fully_pipelined=not fixed and profiling['pipelined'],
                         pipeline_profile_interval=1 if fixed else profiling['interval'])


def mean_service_time(dataset, a=None, b=None, mode='seqoflow'):
    """Mean service time (exec + profiling) of this mode's recorded traces."""
    from sim.load import service_times
    suffix = f'_{mode}' if mode in FIXED_PLANS else ''
    if dataset == 'bio':
        directory = HOME / 'sim' / 'traces' / 'biodex'
        traces = []
        for i in range(9):
            matches = sorted(directory.glob(f't{i}_run*_{a}_{b}{suffix}.json'))
            if not matches:
                raise ValueError(f'no traces for t{i}, a={a}, b={b}, {mode} in {directory}')
            traces.extend(json.loads(path.read_text()) for path in matches)
    else:
        directory = HOME / 'sim' / 'traces' / dataset
        traces = [json.loads((directory / f't{i}{suffix}.json').read_text()) for i in range(9)]
    return mean(map(sum, service_times(traces, True)))


def configure_plans(dataset, plans, seed):
    """Give each plan the configuration a single-query run with this seed uses."""
    for plan_idx in plans:
        if get_use_config():
            set_random_seed(seed)
            set_active_plan_config(dataset, plan_idx, randomize_op_config(dataset, plan_idx))
        else:
            prepare_scan_config(dataset, plan_idx)


def run_online(dataset, schedule, llm, seed, scheduler, mode='seqoflow'):
    """Serve the schedule with a scheduler from online_scheduler."""
    plans = sorted({plan_idx for _, plan_idx in schedule})
    candidates = prepare_plans(dataset, plans, mode)
    configure_plans(dataset, plans, seed)
    worker = threading.Thread(target=scheduler.serve, kwargs={'llm': llm}, daemon=True)
    worker.start()
    logger.info(f"Online arrivals started | queries={len(schedule)} | plans={plans}")

    start = time.perf_counter()
    for qid, (arrival, plan_idx) in enumerate(schedule):
        # Build before the arrival time so that building does not delay it.
        query = Query(qid=qid, db_name=dataset, plan_idx=plan_idx)
        query.init(logical_plan_candidates=candidates(plan_idx), llm=llm)
        time.sleep(max(0.0, start + arrival - time.perf_counter()))
        scheduler.add_query(query)
        lag = time.perf_counter() - start - arrival
        logger.info(f"Added query qid={qid} from plan=t{plan_idx} at t={arrival:.3f}s (lag {lag:.3f}s)")

    logger.info("Finished query arrivals; waiting for scheduler queue to drain")
    while True:
        with scheduler._cv:
            if not scheduler.queue:
                break
        if not worker.is_alive():
            raise RuntimeError('Scheduler worker exited with queries still queued')
        time.sleep(0.2)
    scheduler.stop()
    worker.join(timeout=5)
    logger.info(f"All {len(schedule)} queries completed in {time.perf_counter() - start:.3f}s")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    arrivals = parser.add_mutually_exclusive_group(required=True)
    arrivals.add_argument('--rate', type=float, help='Poisson arrival rate in queries/second')
    arrivals.add_argument('--load', type=float,
                          help='offered-load percentage, converted with the trace mean service time')
    parser.add_argument('--n-queries', type=int, required=True)
    add_mode_argument(parser)
    add_config_argument(parser)
    args = parser.parse_args()
    settings = load_settings(args.config)
    if args.n_queries < 1:
        parser.error('--n-queries must be positive')
    try:
        dataset, plans, a, b = online_workload(settings)
    except ValueError as exc:
        parser.error(str(exc))

    if args.rate is not None:
        rate = args.rate
    else:
        try:
            service = mean_service_time(dataset, a, b, args.mode)
        except (OSError, ValueError) as exc:
            parser.error(f'--load needs recorded traces for this workload (use --rate): {exc}')
        rate = args.load / 100 / service
        logger.info(f"Load {args.load:g}% of mean service {service:.3f}s -> {rate:.5f} q/s")
    if not rate > 0:
        parser.error('the arrival rate must be positive')
    seed = settings['run']['seed']  # arrivals, plan choice and operator configuration
    schedule = arrival_schedule(rate, args.n_queries, seed, plans)
    logger.info(f"Arrival rate {rate:.5f} q/s, seed {seed}")

    apply_settings(settings)  # also sets workload.randomize and run.seed (burst schedules)
    slm, llm = make_models(settings)  # [models] profiles in models.json
    configure_dump(dataset, sorted(set(plans)), settings, rate, args.n_queries, llm, slm, args.mode)
    scheduler = online_scheduler(settings, slm, args.mode)  # [scheduler] policy and parameters
    run_online(dataset, schedule, llm, seed, scheduler, args.mode)


if __name__ == '__main__':
    main()
