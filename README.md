## Navigating Runtime Dynamism in Semantic Query Serving

### 01 Setup

Install the packages and copy the templates. Existing settings are preserved.

```sh
python -m pip install pandas==2.2.3 numpy==1.26.4 requests==2.32.3 datasets==3.5.0 pyarrow==19.0.1 huggingface-hub==0.30.2 pytest
cp -n models.example.json models.json
cp -n default.toml my_exp.toml
```

**Load data.** Download 4,000 records per dataset and rebuild the CSV tables under `data/`.

```sh
python data/prepare.py --dataset {bio|legal|patent}
```

**Configure the engine.**

1. **Set the endpoints.** In `models.json`, fill in `model_name`, `url`, `api_key` and `timeout` for the `slm` and `llm` profiles. Keep credentials local.
2. **Select a query.** In `my_exp.toml`, set `dataset = "bio"` and `plans = [0]` under `[workload]` to try template `t0`. Use `[]` to include all templates.
3. **Check the models.** The names under `[models]` must match the profiles in `models.json`.

For local hosting, install vLLM v1, copy [config.example.json](config.example.json) to `config.json`, edit the server settings and run `python host.py` in a second terminal.

### 02 Run Individual Queries

**Adaptive plan** — profile the query and allow plan changes during execution.

```sh
python -m frontend.build --config my_exp.toml
```

**Fixed plan** — run the same template with plan switching disabled.

```sh
python -m frontend.experiments --config my_exp.toml --mode {pd|pu}
```

| Fixed mode | Plan |
|---|---|
| `pd` | Handwritten plan with predicates pushed down (`handwritten/t<i>_1.json`) |
| `pu` | Handwritten plan with semantic operators pulled up (`handwritten/t<i>_2.json`) |

*Additionally, `--mode static` tries to find the best static candidate and execute it without plan switching, i.e. a post-hoc reference.

### 03 Serve

Choose a scheduler under `[scheduler]` in `my_exp.toml`. Set `policy` to `srtf`, `fcfs`, `mlfq` or `pdb`. Both commands use Poisson arrivals and default to adaptive execution (`--mode seqoflow`). Use `--mode pd` or `--mode pu` for a fixed plan.

**Count 10 arrivals** at an average of one query per second.

```sh
python -m frontend.online --config my_exp.toml --n-queries 10 --rate 1
```

**Measure for 60 seconds** after a 10-second warmup. Allow up to 120 seconds for measured queries to finish.

```sh
python -m frontend.online_con --config my_exp.toml --rate 1 \
  --warmup 10 --duration 60 --followup 120
```

To target 70% load, replace `--rate 1` with `--load 70`. This requires matching service-time traces. For continuous serving, you can supply `--mean-service` in seconds instead.

See [default.toml](default.toml) for profiling, scheduling and logging settings. Append `--help` to a command for its options.

:warning: **Running on all workload settings may take weeks to complete.** On remote APIs, it can be even slower. We recommend first running individual queries in [Section 02](#02-run-individual-queries), collect traces, and run the simulator in [Section 04](#04-simulator), which reproduces the experiments without significant fidelity loss compared to real online serving.

### 04 Simulator

Copy the [simulator settings](sim/sim.example.toml) and point `[traces]` at your trace files. Paths and globs are relative to the repository root.

```sh
cp -n sim/sim.example.toml sim/sim.toml
```

**Obtain traces** by extracting them from run logs. Each record stores the elapsed seconds until the next step or completion (`step_e2e`) and the remaining-time estimate (`est_rm`).

```sh
python -m sim.extract_trace logs/0.log logs/1.log --out-dir sim/traces/
```

Omit `--out-dir` to list query IDs and preview the summary without writing files.

To save only query ID `3` from `logs/1.log`, use `--qid` to select the query and `-o` to name the output file.

```sh
python -m sim.extract_trace logs/1.log --qid 3 -o sim/traces/q3.json
```

`-o` accepts one input log. If you omit `--qid`, it saves only the first query in the summary.

**Continuous run** — set workload and scheduler pairs, loads or arrival rates, and time windows in `[simulation]`.

```sh
python -m sim.run --config sim/sim.toml
```

**Finite run** — set arrival rates, task count and seeds in `[finite]`. Each method gets the same arrivals, plan draws and priorities. Supply the same number of traces for each workload.

```sh
python -m sim.finite_arrivals --config sim/sim.toml
```

Add `--generate-only` to save the workloads without running the simulation.

### 05 Outputs

The `bio`, `legal` and `patent` datasets each use templates `t0.json` through `t8.json`. Look in `data/<dataset>/` for templates and tables, `schema/<dataset>/` for schemas and `config/<dataset>/` for operator settings.

| Output | Location |
|---|---|
| Query results | `<dump.dir>/results/<run_id>/<dataset>_t<plan>_q<qid>.csv` |
| Step dumps | `<dump.dir>/*.jsonl` when `enabled = true` under `[dump]` |
| Continuous serving | `out/online_con/*.json` or the path given by `--output` |
| Continuous simulation | `<output.dir>/summary.csv` and `raw/*.json` when `save_raw = true` |
| Finite simulation | `<finite.output_dir>/latency_summary.csv`, `workloads/` and `raw/` |

---
#### TODO
- [ ]  Profiler usage documentation