import argparse
import json
import logging
import math
from pathlib import Path
import random
import statistics
import threading
import time

from config.config import HOME
from config.settings import add_config_argument, apply_settings, load_settings, make_models
from core.exec import Query, StepwiseScheduler
from frontend.online import (FIXED_PLANS, add_mode_argument, configure_dump, configure_plans,
                             mean_service_time, online_scheduler, online_workload, prepare_plans)
from sim.load import percentile

logger = logging.getLogger(__name__)


class ContinuousProtocol:

    def __init__(self, rate, warmup, duration, followup, seed, plans, pdb_high_fraction=None):
        if not (math.isfinite(rate) and rate > 0):
            raise ValueError('arrival rate must be positive and finite')
        if (not all(math.isfinite(t) and t >= 0 for t in (warmup, duration, followup))
                or duration == 0):
            raise ValueError('duration must be positive; warmup/followup nonnegative and finite')
        if not plans:
            raise ValueError('at least one plan is required')
        self.rate, self.seed, self.plans = rate, seed, list(plans)
        self.warmup, self.duration, self.followup = warmup, duration, followup
        self.end = warmup + duration
        self.deadline = self.end + followup
        self.pdb_high_fraction = pdb_high_fraction  # None: no priority tags (not PreemptDB)
        self._arrivals_rng = random.Random(seed)
        self._plans_rng = random.Random(seed + 1)
        self._priorities_rng = random.Random(seed + 2)
        self.next_arrival = self._arrivals_rng.expovariate(rate)
        self.arrived = self.finished = 0
        self.arrival = {}        # qid -> scheduled arrival time
        self.plan = {}           # qid -> plan index
        self.high = {}           # qid -> PreemptDB high-priority tag
        self.cohort = {}         # measured qid -> arrival, until it completes
        self.completed = {}      # measured qid -> JCT
        self.completion = {}     # qid -> completion time (every query)
        self.service = {}        # qid -> accumulated step (service) time
        self.measured_completions = self.measured_high_completions = 0
        self.measured_high_arrivals = 0
        self.busy = 0.0
        self.backlog_at_end = None
        self.closed = False
        self.now = 0.0
        self._drawn = None

    def draw_next(self):
        if self._drawn is None or self._drawn[0] != self.arrived:
            plan = self.plans[self._plans_rng.randrange(len(self.plans))]
            high = (self._priorities_rng.random() < self.pdb_high_fraction
                    if self.pdb_high_fraction is not None else False)
            self._drawn = (self.arrived, self.next_arrival, plan, high)
        return self._drawn

    def admit(self):
        """Register the drawn arrival (its time has come); schedule the following one."""
        qid, at, plan, high = self.draw_next()
        measured = self.warmup <= at < self.end
        self.arrival[qid], self.plan[qid], self.high[qid] = at, plan, high
        self.service[qid] = 0.0
        if measured:
            self.cohort[qid] = at
            self.measured_high_arrivals += int(high)
        self.arrived += 1
        self.next_arrival = at + self._arrivals_rng.expovariate(self.rate)
        return qid, at, plan, high, measured

    # ---- engine events ----

    def step(self, qid, start, stop):
        """A scheduler step of `qid` ran over [start, stop]."""
        if self.closed:
            return
        self.busy += max(0.0, min(stop, self.end) - max(start, self.warmup))
        self.service[qid] = self.service.get(qid, 0.0) + (stop - start)

    def complete(self, qid, now):
        if self.closed:
            return
        self.finished += 1
        self.completion[qid] = now
        if self.warmup <= now < self.end:
            self.measured_completions += 1
            self.measured_high_completions += int(self.high.get(qid, False))
        if qid in self.cohort:
            self.completed[qid] = now - self.cohort.pop(qid)

    # ---- control ----

    def wake_time(self):
        """When the driver must look again even without engine events."""
        boundary = self.end if self.backlog_at_end is None else self.deadline
        return min(self.next_arrival, boundary)

    def advance(self, now):
        self.now = now
        if self.backlog_at_end is None and now >= self.end:
            self.backlog_at_end = self.arrived - self.finished
        return self.backlog_at_end is not None and (not self.cohort or now >= self.deadline)

    def arrival_due(self, now):
        return now >= self.next_arrival

    def close(self, now):
        self.now, self.closed = now, True

    def result(self):
        pdb = self.pdb_high_fraction is not None
        order = sorted(self.completed)
        jcts = [self.completed[q] for q in order]
        high_jcts = [self.completed[q] for q in order if self.high[q]]
        low_jcts = [self.completed[q] for q in order if not self.high[q]]
        count = len(self.completed) + len(self.cohort)
        censored_high = sum(self.high[q] for q in self.cohort)
        measured_work = sum(self.service[q] for q in self.arrival
                            if self.warmup <= self.arrival[q] < self.end)
        d = self.duration
        return {
            "warmup_seconds": self.warmup, "measurement_seconds": d,
            "followup_limit_seconds": self.followup, "simulation_end_seconds": self.now,
            "measurement_arrivals": count, "completed_measurement_arrivals": len(jcts),
            "censored_count": len(self.cohort), "cohort_complete": not self.cohort,
            "measurement_high_arrivals": self.measured_high_arrivals,
            "measurement_low_arrivals": count - self.measured_high_arrivals,
            "censored_high_count": censored_high,
            "censored_low_count": len(self.cohort) - censored_high,
            "censored_latency_lower_bounds": [self.now - a for a in self.cohort.values()],
            "backlog_at_measurement_end": self.backlog_at_end,
            "backlog_at_stop": self.arrived - self.finished,
            "observed_utilization": self.busy / d,
            "observed_offered_load": measured_work / d,
            "throughput": self.measured_completions / d,
            "high_throughput": self.measured_high_completions / d if pdb else None,
            "low_throughput": ((self.measured_completions - self.measured_high_completions) / d
                               if pdb else None),
            "jcts": jcts,
            "high_jcts": high_jcts if pdb else None,
            "low_jcts": low_jcts if pdb else None,
            "mean_jct": statistics.mean(jcts) if jcts else None,
            "p50_jct": percentile(jcts, 50), "p95_jct": percentile(jcts, 95),
            "p99_jct": percentile(jcts, 99),
            "high_p50_jct": percentile(high_jcts, 50) if pdb else None,
            "high_p99_jct": percentile(high_jcts, 99) if pdb else None,
            "low_p50_jct": percentile(low_jcts, 50) if pdb else None,
            "low_p99_jct": percentile(low_jcts, 99) if pdb else None,
        }


def serve_continuous(protocol, scheduler, llm, make_query, stop_timeout=60.0):
    cond = threading.Condition()
    t0 = time.perf_counter()

    def clock():
        return time.perf_counter() - t0

    original_on_step = scheduler._on_step

    def on_step(qid, step_time, done):
        original_on_step(qid, step_time, done)
        now = clock()
        with cond:
            protocol.step(qid, now - step_time, now)
            if done:
                protocol.complete(qid, now)
            cond.notify_all()

    scheduler._on_step = on_step
    stepwise = isinstance(scheduler, StepwiseScheduler)
    queries, lags = {}, {}
    worker = threading.Thread(target=scheduler.serve, kwargs={'llm': llm}, daemon=True)
    worker.start()

    qid, _, plan, _ = protocol.draw_next()
    ready = make_query(qid, plan)
    try:
        while True:
            with cond:
                while True:
                    if not worker.is_alive():
                        raise RuntimeError('scheduler worker exited during the run')
                    now = clock()
                    if protocol.advance(now):
                        protocol.close(now)
                        break
                    if protocol.arrival_due(now):
                        qid, at, plan, high, measured = protocol.admit()
                        break
                    cond.wait(timeout=max(0.0, protocol.wake_time() - now))
            if protocol.closed:
                break

            query = ready
            if stepwise:
                scheduler.add_query(query, high=high)
            else:
                scheduler.add_query(query)
            queries[qid] = query
            lags[qid] = clock() - at
            logger.info('Added query qid=%d plan=t%d at t=%.3fs (lag %.3fs)%s%s', qid, plan, at,
                        lags[qid], ' measured' if measured else '', ' high' if high else '')
            nqid, _, nplan, _ = protocol.draw_next()
            ready = make_query(nqid, nplan)
    finally:
        scheduler.stop()
        worker.join(timeout=stop_timeout)
        scheduler._on_step = original_on_step

    return {
        'arrivals_total': protocol.arrived,
        'max_arrival_lag_seconds': max(lags.values(), default=0.0),
        'mean_arrival_lag_seconds': statistics.mean(lags.values()) if lags else 0.0,
        'worker_stopped': not worker.is_alive(),
        'queries': [
            {'qid': q, 'plan': protocol.plan[q], 'arrival': protocol.arrival[q],
             'admitted_lag': lags.get(q), 'measured': protocol.warmup <= protocol.arrival[q] < protocol.end,
             'high': protocol.high[q], 'completion': protocol.completion.get(q),
             'jct': (protocol.completion[q] - protocol.arrival[q]) if q in protocol.completion else None,
             'service': protocol.service.get(q, 0.0),
             'steps': queries[q].completed_step if q in queries else 0}
            for q in sorted(protocol.arrival)],
    }


def scheduler_fields(scheduler, policy):
    """The simulator's per-policy result fields, read from the engine scheduler."""
    s = scheduler
    return {
        'scheduler': policy,
        'aging_alpha': s.srtf_alpha if policy == 'srtf' else None,
        'srtf_smoothing': s.srtf_smoothing if policy == 'srtf' else None,
        'mlfq_levels': len(s._quanta) if policy == 'mlfq' else None,
        'mlfq_base_quantum': s._quanta[0] if policy == 'mlfq' else None,
        'mlfq_quanta': list(s._quanta) if policy == 'mlfq' else None,
        'mlfq_boost_interval': s.mlfq_boost_interval if policy == 'mlfq' else None,
        'pdb_batch_size': s.pdb_batch_size if policy == 'pdb' else None,
        'pdb_starvation_threshold': s.pdb_starvation_threshold if policy == 'pdb' else None,
        'pdb_admission_interval': s.pdb_admission_interval if policy == 'pdb' else None,
        'pdb_priority_mode': 'random_tags' if policy == 'pdb' else None,
        'pdb_high_priority_fraction': s.pdb_high_fraction if policy == 'pdb' else None,
        'pdb_high_trace_ids': None,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    control = parser.add_mutually_exclusive_group(required=True)
    control.add_argument('--rate', type=float, help='Poisson arrival rate in queries/second')
    control.add_argument('--load', type=float,
                         help='offered load in percent of the mean service time')
    add_mode_argument(parser)
    parser.add_argument('--mean-service', type=float, default=None,
                        help='mean service time in seconds for --load and the reported load '
                             '(default: mean exec+prf of the sim traces of this --mode and workload)')
    parser.add_argument('--warmup', type=float, default=1000.0,
                        help='seconds of unmeasured arrivals before the window (sim default)')
    parser.add_argument('--duration', type=float, default=10000.0,
                        help='seconds of the measurement window (sim default)')
    parser.add_argument('--followup', type=float, default=10000.0,
                        help='seconds after the window before unfinished cohort members '
                             'are censored (sim default)')
    parser.add_argument('--stop-timeout', type=float, default=60.0,
                        help='seconds to wait for the in-flight step after the run stops')
    parser.add_argument('--output', type=Path, default=None,
                        help='result JSON (default: out/online_con/<policy>_<workload>_<control><value>'
                             '_seed<seed>.json; <workload> is <a>_<b> for bio, else the dataset; '
                             'pd / pu add their name after the policy)')
    add_config_argument(parser)
    return parser, parser.parse_args(argv)


def main(argv=None):
    parser, args = parse_args(argv)
    settings = load_settings(args.config)
    try:
        dataset, plans, a, b = online_workload(settings)
    except ValueError as exc:
        parser.error(str(exc))
    workload_tag = f'{a}_{b}' if dataset == 'bio' else dataset
    mean_service = args.mean_service
    if mean_service is None:
        try:
            mean_service = mean_service_time(dataset, a, b, args.mode)
        except (OSError, ValueError) as exc:
            if args.load is not None:
                parser.error(f'--load needs --mean-service or sim traces for {workload_tag}: {exc}')
    if mean_service is not None and not (math.isfinite(mean_service) and mean_service > 0):
        parser.error('--mean-service must be positive')
    if args.rate is not None:
        rate, control_mode = args.rate, 'arrival_rate'
    else:
        rate, control_mode = args.load / 100 / mean_service, 'load'
    seed = settings['run']['seed']
    policy = settings['scheduler']['policy']
    try:
        protocol = ContinuousProtocol(
            rate, args.warmup, args.duration, args.followup, seed, plans,
            settings['scheduler']['pdb_high_fraction'] if policy == 'pdb' else None)
    except ValueError as exc:
        parser.error(str(exc))
    if args.stop_timeout < 0:
        parser.error('--stop-timeout must be nonnegative')

    apply_settings(settings)
    slm, llm = make_models(settings)
    templates = sorted(set(plans))
    configure_dump(dataset, templates, settings, rate, 0, llm, slm, args.mode, tag='con')
    candidates = prepare_plans(dataset, templates, args.mode)
    configure_plans(dataset, templates, seed)
    scheduler = online_scheduler(settings, slm, args.mode)

    def make_query(qid, plan):
        query = Query(qid=qid, db_name=dataset, plan_idx=plan)
        query.init(logical_plan_candidates=candidates(plan), llm=llm)
        return query

    logger.info('Continuous arrivals: lambda=%.5f q/s warmup=%gs duration=%gs followup=%gs '
                'mode=%s policy=%s plans=%s seed=%d', rate, args.warmup, args.duration, args.followup,
                args.mode, policy, plans, seed)
    engine = serve_continuous(protocol, scheduler, llm, make_query, args.stop_timeout)
    offered = rate * mean_service if mean_service is not None else None
    result = {
        **scheduler_fields(scheduler, policy),
        'control_mode': control_mode,
        'load': offered, 'load_percent': 100 * offered if offered is not None else None,
        'requested_load': args.load / 100 if control_mode == 'load' else None,
        'requested_arrival_rate': rate if control_mode == 'arrival_rate' else None,
        'lambda': rate, 'mean_service_time': mean_service, 'service_time': 'exec+prf',
        'seed': seed,
        'steady_state_eligible': offered < 1 if offered is not None else None,
        **protocol.result(),
        'engine': 'online_con', 'mode': args.mode, 'dataset': dataset, 'a': a, 'b': b, 'plans': plans,
        **engine,
    }
    name = f'{policy}_{args.mode}' if args.mode in FIXED_PLANS else policy
    output = args.output or (HOME / 'out' / 'online_con' /
                             f"{name}_{workload_tag}_{control_mode}{args.load if args.load is not None else rate:g}"
                             f"_seed{seed}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, allow_nan=False, indent=1) + '\n')

    from core.run_log import events
    events.info('output=%s', output)
    return result


if __name__ == '__main__':
    main()
