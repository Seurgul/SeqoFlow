"""Extract step_e2e JSON traces from SeqoFlow run logs."""

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import re
import sys

try:
    from sim.load import service_times
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from sim.load import service_times

TS_RE = r'(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3})'
SRTF_RE = re.compile(
    rf'^{TS_RE} SRTF q=(?P<q>\S+) step=(?P<step>\d+) remaining_s=(?P<rem>\S+)'
)
PLAN_RE = re.compile(
    rf'^{TS_RE} q=(?P<q>\S+) step=(?P<step>\d+) candidate=\d+(?: profile=.*?)? plan=$'
)
DONE_RE = re.compile(
    rf'^{TS_RE} q=(?P<q>\S+) completed e2e_s=(?P<e2e>[0-9.]+)'
)
OUT_RE = re.compile(
    rf'^{TS_RE} q=(?P<q>\S+) output='
)


def _parse_ts(text: str) -> float:
    return datetime.strptime(text, '%Y-%m-%d %H:%M:%S,%f').timestamp()


def extract_traces(log_path: Path):
    """Return {qid: (trace_steps, logged_e2e_or_None)} for all queries in log_path."""
    srtf = {}      # qid -> {step: (ts, est_rm)}
    plan = {}      # qid -> {step: ts}
    done = {}      # qid -> (ts, e2e)
    output = {}    # qid -> ts

    with open(log_path, 'r', encoding='utf-8', errors='replace') as fh:
        for line in fh:
            m = SRTF_RE.match(line)
            if m:
                qid = m.group('q')
                step = int(m.group('step'))
                raw = float(m.group('rem'))
                est_rm = raw if math.isfinite(raw) else 0.0
                srtf.setdefault(qid, {})[step] = (_parse_ts(m.group('ts')), est_rm)
                continue

            m = PLAN_RE.match(line)
            if m:
                qid = m.group('q')
                step = int(m.group('step'))
                plan.setdefault(qid, {})[step] = _parse_ts(m.group('ts'))
                continue

            m = DONE_RE.match(line)
            if m:
                qid = m.group('q')
                done[qid] = (_parse_ts(m.group('ts')), float(m.group('e2e')))
                continue

            m = OUT_RE.match(line)
            if m:
                output[m.group('q')] = _parse_ts(m.group('ts'))
                continue

    qids = sorted(set(srtf) | set(plan), key=lambda q: (int(q) if q.isdigit() else math.inf, q))
    results = {}

    for qid in qids:
        q_srtf = srtf.get(qid, {})
        q_plan = plan.get(qid, {})
        steps = sorted(set(q_srtf) | set(q_plan))
        if not steps:
            continue

        end_ts = done[qid][0] if qid in done else output.get(qid)
        logged_e2e = done[qid][1] if qid in done else None
        trace = []

        for idx, step in enumerate(steps):
            if step in q_srtf:
                start_ts, est_rm = q_srtf[step]
            else:
                start_ts, est_rm = q_plan[step], 0.0

            next_step = steps[idx + 1] if idx + 1 < len(steps) else None
            if next_step is not None:
                next_ts = (q_srtf[next_step][0] if next_step in q_srtf
                           else q_plan[next_step])
            else:
                next_ts = end_ts

            step_e2e = max(0.0, (next_ts - start_ts) if next_ts is not None else 0.0)
            trace.append({
                'step_e2e': round(step_e2e, 6),
                'est_rm': round(est_rm, 6),
            })

        results[qid] = (trace, logged_e2e)

    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('logs', nargs='+', type=Path, help='One or more SeqoFlow log files')
    parser.add_argument('-o', '--output', type=Path, default=None,
                        help='Output JSON path (single log file only)')
    parser.add_argument('--out-dir', type=Path, default=None,
                        help='Directory to write <log_stem>.json (or <stem>_q<id>.json)')
    parser.add_argument('--qid', type=str, default=None,
                        help='Query ID to extract (default: first/only query in each log)')
    args = parser.parse_args(argv)

    if args.output and args.out_dir:
        parser.error('Use either -o/--output or --out-dir, not both')
    if args.output and len(args.logs) != 1:
        parser.error('-o/--output requires a single input log file; use --out-dir for multiple')

    for log_path in args.logs:
        extracted = extract_traces(log_path)
        if not extracted:
            parser.error(f'No query steps found in {log_path}')

        if args.qid is not None:
            if args.qid not in extracted:
                parser.error(f'qid={args.qid!r} not found in {log_path} (available: {list(extracted)})')
            selected = [(args.qid, extracted[args.qid])]
        elif args.output is not None or len(extracted) == 1:
            qid = next(iter(extracted))
            selected = [(qid, extracted[qid])]
        else:
            selected = list(extracted.items())

        for qid, (trace, logged_e2e) in selected:
            service_times([trace])
            tot = sum(s['step_e2e'] for s in trace)

            if args.output is not None:
                dest = args.output
            elif args.out_dir is not None:
                suffix = '' if len(selected) == 1 else f'_q{qid}'
                dest = args.out_dir / f'{log_path.stem}{suffix}.json'
            else:
                dest = None

            if dest is not None:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(json.dumps(trace, indent=2) + '\n', encoding='utf-8')
                target = str(dest)
            else:
                target = '(dry-run, pass -o or --out-dir to write)'

            e2e_str = f' logged_e2e={logged_e2e:.4f}s' if logged_e2e is not None else ''
            print(f'{log_path} q={qid}: steps={len(trace)} step_e2e_sum={tot:.4f}s'
                  f'{e2e_str} -> {target}')


if __name__ == '__main__':
    main()
