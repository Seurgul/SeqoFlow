"""Run continuous-load simulations from a standalone simulator TOML config."""

import argparse
import csv
import glob
import json
from pathlib import Path
from statistics import mean
import sys
import tomllib

try:
    from sim.load import load_e2e_traces, service_times, simulate
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from sim.load import load_e2e_traces, service_times, simulate

ROOT = Path(__file__).resolve().parents[1]
VALID_SCHEDULERS = ("fcfs", "srtf", "mlfq", "pdb")
SUMMARY_FIELDS = (
    "workload", "scheduler", "control_mode", "control_value",
    "mean_service_s", "seeds", "censored_count", "throughput_qps",
    "mean_jct", "p50_jct", "p95_jct", "p99_jct",
)


def _auto_float(value):
    if value is None or value == "auto":
        return None
    return float(value)


def _resolve_trace_paths(patterns):
    if isinstance(patterns, str):
        patterns = [patterns]
    paths = []
    for pat in patterns:
        p = Path(pat)
        full = str(p if p.is_absolute() else ROOT / p)
        matched = sorted(Path(m) for m in glob.glob(full, recursive=True) if Path(m).is_file())
        if not matched:
            raise ValueError(f"No trace files matched pattern {pat!r}")
        paths.extend(matched)
    # Preserve order while deduplicating.
    return list(dict.fromkeys(paths))


def _scheduler_kwargs(cfg):
    return {
        "alpha": float(cfg.get("srtf_alpha", 0.1)),
        "srtf_smoothing": float(cfg.get("srtf_smoothing", 0.2)),
        "mlfq_levels": int(cfg.get("mlfq_levels", 4)),
        "mlfq_base_quantum": _auto_float(cfg.get("mlfq_base_quantum", "auto")),
        "mlfq_boost_interval": _auto_float(cfg.get("mlfq_boost_interval", "auto")),
        "pdb_batch_size": int(cfg.get("pdb_batch_size", 4)),
        "pdb_starvation_threshold": float(cfg.get("pdb_starvation_threshold", 0.75)),
        "pdb_admission_interval": _auto_float(cfg.get("pdb_admission_interval", "auto")),
        "pdb_high_priority_fraction": float(cfg.get("pdb_high_fraction", 0.2)),
    }


def _resolve_pairs(workloads, sim_cfg):
    pairs_raw = sim_cfg.get("pairs") or []
    schedulers = sim_cfg.get("schedulers") or []
    if pairs_raw and schedulers:
        raise ValueError("Set either [simulation] pairs or schedulers, not both")
    if pairs_raw:
        pairs = []
        for item in pairs_raw:
            parts = item.split(":")
            if len(parts) != 2:
                raise ValueError(f"Invalid pair {item!r}; expected 'workload:scheduler'")
            w, s = parts[0].strip(), parts[1].strip().lower()
            if w not in workloads:
                raise ValueError(f"Unknown workload {w!r} in pairs (defined: {list(workloads)})")
            if s not in VALID_SCHEDULERS:
                raise ValueError(f"Unknown scheduler {s!r} (choose from {VALID_SCHEDULERS})")
            pairs.append((w, s))
        return pairs
    if not schedulers:
        schedulers = ["srtf"]
    for s in schedulers:
        if s.lower() not in VALID_SCHEDULERS:
            raise ValueError(f"Unknown scheduler {s!r} (choose from {VALID_SCHEDULERS})")
    return [(w, s.lower()) for w in workloads for s in schedulers]


def run_config(config_path: Path):
    cfg = tomllib.loads(config_path.read_text(encoding="utf-8"))
    trace_cfg = cfg.get("traces") or {}
    sim_cfg = cfg.get("simulation") or {}
    sched_kwargs = _scheduler_kwargs(cfg.get("scheduler") or {})
    out_cfg = cfg.get("output") or {}

    if not trace_cfg:
        raise ValueError("[traces] must define at least one workload")

    pairs = _resolve_pairs(trace_cfg, sim_cfg)
    loads = list(sim_cfg.get("loads") or [])
    rates = list(sim_cfg.get("arrival_rates") or [])
    if bool(loads) == bool(rates):
        raise ValueError("Set exactly one of [simulation] loads or arrival_rates")
    control_mode = "load" if loads else "arrival_rate"
    controls = loads if loads else rates

    seeds = [int(s) for s in (sim_cfg.get("seeds") or [47])]
    warmup = float(sim_cfg.get("warmup", 1000.0))
    duration = float(sim_cfg.get("duration", 10000.0))
    followup = float(sim_cfg.get("followup", 10000.0))

    needed_workloads = dict.fromkeys(w for w, _ in pairs)
    loaded = {}
    for w in needed_workloads:
        paths = _resolve_trace_paths(trace_cfg[w])
        traces = load_e2e_traces(paths)
        loaded[w] = (paths, traces, mean(map(sum, service_times(traces))))

    out_dir = Path(out_cfg.get("dir", "sim/results/custom"))
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    save_raw = bool(out_cfg.get("save_raw", True))
    out_dir.mkdir(parents=True, exist_ok=True)
    if save_raw:
        (out_dir / "raw").mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for workload, scheduler in pairs:
        _, traces, mean_service = loaded[workload]
        for value in controls:
            runs = []
            for seed in seeds:
                kwargs = dict(
                    scheduler=scheduler, warmup=warmup, duration=duration,
                    followup=followup, seed=seed, **sched_kwargs,
                )
                if control_mode == "load":
                    if value <= 100:
                        kwargs["load"] = value / 100.0
                    else:
                        kwargs["arrival_rate"] = (value / 100.0) / mean_service
                else:
                    kwargs["arrival_rate"] = float(value)

                res = simulate(traces, **kwargs)
                runs.append(res)
                if save_raw:
                    tag = f"{workload}_{scheduler}_{control_mode}{value:g}_seed{seed}.json"
                    (out_dir / "raw" / tag).write_text(json.dumps(res, indent=2) + "\n")

            row = {
                "workload": workload,
                "scheduler": scheduler,
                "control_mode": control_mode,
                "control_value": value,
                "mean_service_s": round(mean_service, 4),
                "seeds": len(seeds),
                "censored_count": sum(r["censored_count"] for r in runs),
                "throughput_qps": round(mean(r["throughput"] for r in runs), 6),
                "mean_jct": round(mean(r["mean_jct"] for r in runs), 4),
                "p50_jct": round(mean(r["p50_jct"] for r in runs), 4),
                "p95_jct": round(mean(r["p95_jct"] for r in runs), 4),
                "p99_jct": round(mean(r["p99_jct"] for r in runs), 4),
            }
            summary_rows.append(row)
            label = f"{value:g}%" if control_mode == "load" else f"{value:g}qps"
            print(
                f"{workload:10s} {scheduler:4s} {label:>8s} | "
                f"mean={row['mean_jct']:7.2f}s p50={row['p50_jct']:7.2f}s "
                f"p99={row['p99_jct']:7.2f}s qps={row['throughput_qps']:.5f} "
                f"censored={row['censored_count']}",
                flush=True,
            )

    summary_path = out_dir / "summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"Summary written to {summary_path}")
    return summary_rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).resolve().parent / "sim.toml",
        help="Path to simulator TOML config (default: sim/sim.toml)",
    )
    args = parser.parse_args(argv)
    run_config(args.config)


if __name__ == "__main__":
    main()
