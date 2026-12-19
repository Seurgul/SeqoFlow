import argparse
import copy
import os
import tomllib
from pathlib import Path

from config.randomize import DEFAULT_BATCH_SIZE, DEFAULT_RANDOM_SEED

DATASETS = ('bio', 'legal', 'patent')
POLICIES = ('srtf', 'fcfs', 'mlfq', 'pdb')
AUTO = 'auto'  # sim: derive from the traces; engine: StepwiseScheduler's built-in default

DEFAULTS = {
    'run': {'seed': DEFAULT_RANDOM_SEED, 'batch_size': DEFAULT_BATCH_SIZE},
    'workload': {'dataset': 'bio', 'plans': [], 'randomize': True, 'a': 0.2, 'b': 'h'},
    'scheduler': {'policy': 'srtf', 'srtf_alpha': 0.1, 'srtf_smoothing': 0.2,
                  'mlfq_levels': 4, 'mlfq_base_quantum': AUTO, 'mlfq_boost_interval': AUTO,
                  'pdb_batch_size': 4, 'pdb_starvation_threshold': 0.75,
                  'pdb_admission_interval': AUTO, 'pdb_high_fraction': 0.2, 'pdb_seed': 0},
    'execution': {'full_batch': False},
    'profiling': {'piggyback': False, 'pipelined': False, 'interval': 1, 'budget': 20},
    'models': {'slm': 'slm', 'llm': 'llm'},
    'fluctuation': {'mode': 'off', 'percent': 0, 'bursts': 3},
    'llm': {'max_concurrency': 0},
    'logging': {'level': 'info'},
    'dump': {'enabled': True, 'dir': ''},
}


def _check_type(where, value, default):
    if default == AUTO:
        if value == AUTO or (isinstance(value, (int, float)) and not isinstance(value, bool)):
            return
        raise ValueError(f'{where} must be a number or "auto", got {value!r}')
    if isinstance(default, list):
        if not isinstance(value, list) or not all(
                isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in value):
            raise ValueError(f'{where} must be a list of nonnegative integers, got {value!r}')
        if len(set(value)) != len(value):
            raise ValueError(f'{where} must not contain duplicates, got {value!r}')
        return
    expected = float if isinstance(default, float) else type(default)
    ok = (isinstance(value, bool) if expected is bool else
          isinstance(value, (int, float)) and not isinstance(value, bool) if expected is float else
          isinstance(value, expected) and not isinstance(value, bool))
    if not ok:
        raise ValueError(f'{where} must be {expected.__name__}, got {value!r}')


def file_values(path) -> dict:
    """Only the tables and keys written in the TOML file at `path`, validated."""
    if path is None:
        return {}
    with open(Path(path), 'rb') as f:
        data = tomllib.load(f)
    for table, values in data.items():
        if table not in DEFAULTS or not isinstance(values, dict):
            raise ValueError(f'{path}: unknown table [{table}]; expected {sorted(DEFAULTS)}')
        for key, value in values.items():
            if key not in DEFAULTS[table]:
                raise ValueError(f'{path}: unknown key {table}.{key}; expected {sorted(DEFAULTS[table])}')
            _check_type(f'{path}: {table}.{key}', value, DEFAULTS[table][key])
    if data.get('logging', {}).get('level', 'info').lower() not in {
            'debug', 'info', 'warning', 'error', 'critical', 'off'}:
        raise ValueError(f'{path}: invalid logging.level')
    workload, scheduler = data.get('workload', {}), data.get('scheduler', {})
    if workload.get('dataset', 'bio') not in DATASETS:
        raise ValueError(f'{path}: workload.dataset must be one of {DATASETS}')
    if scheduler.get('policy', 'srtf') not in POLICIES:
        raise ValueError(f'{path}: scheduler.policy must be one of {POLICIES}')
    return data


def load_settings(path=None) -> dict:
    """Defaults overlaid with the TOML file at `path`; unknown tables/keys and wrong types are errors."""
    stale = sorted(k for k in os.environ if k.startswith('SEM_QUERY_'))
    if stale:
        raise RuntimeError(f'{", ".join(stale)} no longer configure runs; unset them and put '
                           'the values in a TOML file passed with --config (see default.toml)')
    settings = copy.deepcopy(DEFAULTS)
    for table, values in file_values(path).items():
        settings[table].update(values)
    if settings['profiling']['piggyback']:
        settings['profiling']['pipelined'] = True
    return settings


def plan_indices(settings: dict) -> list:
    """workload.plans, or every t<N>.json template of workload.dataset when it is empty."""
    from config.config import HOME
    if settings['workload']['plans']:
        return list(settings['workload']['plans'])
    found = sorted(int(p.stem[1:]) for p in (HOME / 'data' / settings['workload']['dataset']).glob('t*.json')
                   if p.stem[1:].isdigit())
    if not found:
        raise ValueError(f"no plan templates in data/{settings['workload']['dataset']}/")
    return found


def make_scheduler(table: dict = None, **kwargs):
    """Build Scheduler or StepwiseScheduler from a [scheduler] table."""
    from core.exec import Scheduler, StepwiseScheduler
    s = {**DEFAULTS['scheduler'], **(table or {})}
    common = dict(policy=s['policy'], srtf_alpha=s['srtf_alpha'],
                  srtf_smoothing=s['srtf_smoothing'], **kwargs)
    if s['policy'] not in StepwiseScheduler.POLICIES:
        return Scheduler(**common)
    extra = {key: s[key] for key in ('mlfq_levels', 'pdb_batch_size', 'pdb_starvation_threshold',
                                     'pdb_high_fraction', 'pdb_seed')}
    extra.update({key: float(s[key]) for key in
                  ('mlfq_base_quantum', 'mlfq_boost_interval', 'pdb_admission_interval')
                  if s[key] != AUTO})
    return StepwiseScheduler(**common, **extra)


# ---- simulator side ----

# Map [scheduler] keys to sim.load keywords (policy and pdb_seed are engine-only).
SIM_SCHEDULER_NAMES = {
    'srtf_alpha': 'alpha', 'srtf_smoothing': 'srtf_smoothing',
    'mlfq_levels': 'mlfq_levels', 'mlfq_base_quantum': 'mlfq_base_quantum',
    'mlfq_boost_interval': 'mlfq_boost_interval', 'pdb_batch_size': 'pdb_batch_size',
    'pdb_starvation_threshold': 'pdb_starvation_threshold',
    'pdb_admission_interval': 'pdb_admission_interval',
    'pdb_high_fraction': 'pdb_high_priority_fraction',
}
POLICY_KWARGS = ('alpha', 'srtf_smoothing', 'mlfq_levels', 'mlfq_base_quantum',
                 'mlfq_boost_interval', 'pdb_batch_size', 'pdb_starvation_threshold',
                 'pdb_admission_interval')  # what sim.load.Policy accepts


def sim_config_values(argv=None) -> dict:
    """The tables/keys written in the file named by --config in argv (sys.argv by default)."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--config', type=Path, default=None)
    known, _ = pre.parse_known_args(argv)
    return file_values(known.config)


def sim_scheduler_kwargs(values: dict, base: dict = None) -> dict:
    """`base` sim scheduler kwargs overlaid with the [scheduler] keys in `values` ("auto" -> None)."""
    kwargs = dict(base or {})
    for key, value in values.get('scheduler', {}).items():
        if key in SIM_SCHEDULER_NAMES:
            kwargs[SIM_SCHEDULER_NAMES[key]] = None if value == AUTO else value
    return kwargs


def sim_trace_group(values: dict, a=None, b=None) -> tuple:
    """(a, b) trace labels: the file's [workload] a/b where given, else the fallbacks."""
    workload = values.get('workload', {})
    return (f"{workload['a']:g}" if 'a' in workload else a, workload.get('b', b))


def sim_check_workload(parser, values, datasets=None, all_plans=9) -> None:
    """parser.error when the file asks for a dataset or a plan subset this sim script cannot run."""
    workload = values.get('workload', {})
    if datasets is not None and workload.get('dataset', datasets[0]) not in datasets:
        parser.error(f"workload.dataset = {workload['dataset']!r}: this script runs {datasets} only")
    if all_plans and 'plans' in workload and workload['plans'] and \
            sorted(workload['plans']) != list(range(all_plans)):
        parser.error(f'workload.plans = {workload["plans"]}: this sweep needs all {all_plans} '
                     'templates (plan subsets are supported by sim.load)')


def add_sim_config_argument(parser) -> None:
    parser.add_argument('--config', type=Path, default=None,
                        help='TOML settings shared with the engine: [workload] dataset/plans/a/b '
                             'and [scheduler] parameters become defaults; flags still win')


def trace_group(settings: dict) -> tuple:
    """(a, b) as the sim trace labels spell them, e.g. ('0.2', 'h')."""
    return f"{settings['workload']['a']:g}", settings['workload']['b']


def apply_settings(settings: dict) -> None:
    """Push the settings into the process-wide setters (validation happens there)."""
    from config import randomize
    from core.llm import set_max_concurrency
    from core.runtime_dump import set_dump
    from core.run_log import configure
    configure(settings['logging']['level'])

    run, workload, profiling = settings['run'], settings['workload'], settings['profiling']
    if profiling['interval'] < 1:
        raise ValueError('profiling.interval must be at least 1')
    if profiling['budget'] < 1:
        raise ValueError('profiling.budget must be positive')
    randomize.set_use_config(workload['randomize'])
    randomize.set_random_seed(run['seed'])
    randomize.set_batch_size(run['batch_size'])
    randomize.set_workload(workload['a'], workload['b'])
    randomize.set_fluctuation(**settings['fluctuation'])
    if settings['fluctuation']['mode'] != 'off':
        if workload['dataset'] != 'bio' or any(
                p not in randomize.FLUCTUATION_SOURCES for p in workload['plans']):
            raise ValueError("fluctuation (mode 'on' or 'burst') supports workload.dataset = "
                             "'bio' with plans t0-t8 only")
    if not randomize.get_use_config() and settings['fluctuation']['mode'] != 'off':
        randomize.logger.warning('Fluctuation mode %r has no effect with workload.randomize = false',
                                 settings['fluctuation']['mode'])
    set_max_concurrency(settings['llm']['max_concurrency'])
    set_dump(settings['dump']['enabled'], settings['dump']['dir'] or None)


def make_models(settings: dict):
    """(slm, llm) VLLMWrappers built from the models.json profiles named in [models]."""
    from config.models import model_args
    from core.llm import VLLMWrapper
    llm = VLLMWrapper(**model_args(settings['models']['llm']))
    if settings['profiling']['piggyback']:
        llm.piggyback = True
        return llm, llm
    return VLLMWrapper(**model_args(settings['models']['slm'])), llm


def add_config_argument(parser) -> None:
    parser.add_argument('--config', type=Path, default=None,
                        help='TOML run settings: seed, workload (dataset, plans, a, b), scheduler, '
                             'execution, profiling, models, fluctuation, LLM concurrency, dumps '
                             '(default: the values in default.toml)')
