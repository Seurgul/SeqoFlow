"""Engine events on stdout, interactive progress on stderr when logging is off."""
import logging
import sys

events = logging.getLogger('seqoflow')
events.propagate = False


def configure(level):
    # Legacy optimizer and library diagnostics are separate from run events.
    logging.basicConfig(format='%(levelname)s %(message)s')
    events.disabled = level.upper() == 'OFF'
    events.setLevel(logging.ERROR if events.disabled else level.upper())
    logging.getLogger().setLevel(max(logging.ERROR if events.disabled else logging.WARNING, events.level))
    events.handlers.clear()
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
    events.addHandler(handler)


def scans(query):
    return [op for op in query.oid_map.values() if op.__type_id__.name == 'SCAN']


def log_plan(query, subquery, reason=None):
    if events.isEnabledFor(logging.INFO):
        events.info('q=%s step=%d candidate=%d%s plan=\n%s', query.qid,
                    query.completed_step + 1, query.active_subq.best_id,
                    f' profile={reason}' if reason else '', subquery.verbose(query.oid_map))


def log_completion(query):
    execution, profile = query.execution_tokens, query.profile_tokens
    prefill, decode, cost = (a + b for a, b in zip(execution, profile))
    events.info('q=%s completed e2e_s=%.4f prefill=%d decode=%d total_tokens=%d '
                'token_cost=%d execution_cost=%d profile_cost=%d',
                query.qid, query.end_time - query.start_time, prefill, decode,
                prefill + decode, cost, execution[2], profile[2])


def progress(query, done=False):
    if not events.disabled:
        return
    parts = [f'q{query.qid} t{query.plan_idx} step {query.completed_step}']
    for source in scans(query):
        count = min(source.cursor, source.tot)
        filled = 12 * count // source.tot if source.tot else 12
        parts.append(f'{source.table_name} [{"#" * filled}{"-" * (12 - filled)}] {count}/{source.tot}')
    if done:
        parts.append('done')
    tty = sys.stderr.isatty()
    print(('\r\033[K' if tty else '') + '  '.join(parts), file=sys.stderr,
          end='\n' if done or not tty else '', flush=True)


def preempt(previous, current):
    if events.disabled:
        print(('\n' if sys.stderr.isatty() else '') + f'preempt q{previous} -> q{current}',
              file=sys.stderr, flush=True)
