import glob
from pathlib import Path
import logging
from core.run_log import configure, events
import json
import argparse
import random
import threading
import time

from opt.logic_op import Plan
from opt.memo import get_memoizer
from opt.serialize import load_plan, dump_plan
from config.config import HOME, prepare_plan_config
from config.randomize import set_use_config
from config.settings import add_config_argument, load_settings, plan_indices
from frontend.build import create_workspace
from core.exec import Query, Scheduler
from core.llm import VLLMWrapper
from core.profiler import Profiler, get_profiler, init_profiler


logger = logging.getLogger(__name__)

def enumerate_plans(dataset, plan_idx):
    """Enumerate one template's plans into plans/<dataset>/<name>/."""
    plan_name, path = create_workspace(f"{HOME}/data/{dataset}/t{plan_idx}.json", dataset)

    st = time.perf_counter()
    plan = Plan(load_plan(path))
    # plan.assign_oid()
    plan.populate_props()
    plan.pushup(plan.root)
    dump_plan(plan.root, f"{HOME}/plans/{dataset}/{plan_name}/{plan_name}_pu.json")
    plan.pushdown()
    ed = time.perf_counter()
    memo = get_memoizer()
    events.info(f"Plan enumeration for t{plan_idx} took {ed - st:.4f} seconds, {len(memo._memo)} plans enumerated.")

    for i, cand in enumerate(memo._memo):
        cand.populate_props()
        dump_plan(cand.root, f"{HOME}/plans/{dataset}/{plan_name}/{plan_name}_{i}.json")
    logger.debug(f"Wrote {len(memo._memo)} candidates to {HOME}/plans/{dataset}/{plan_name}/")
    memo.clear()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plan enumeration script")
    add_config_argument(parser)
    args = parser.parse_args()
    settings = load_settings(args.config)
    configure(settings['logging']['level'])
    set_use_config(settings['workload']['randomize'])
    dataset = settings['workload']['dataset']
    for plan_idx in plan_indices(settings):  # [workload] plans; [] = every template
        enumerate_plans(dataset, plan_idx)
