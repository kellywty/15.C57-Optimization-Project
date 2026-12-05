# 15.C57-Optimization-Project

GPU job scheduling under resource constraints: a time-indexed MILP vs. FCFS / SJF / EDF list scheduling,
on jobs from the Alibaba PAI GPU trace ([cluster-trace-gpu-v2020](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020)).

## Layout

| Path | What it does |
|---|---|
| `data.ipynb` | Downloads the job, task and instance tables (~760 MB) and builds `data/processed/jobs_clean.parquet` |
| `main.ipynb` | Window selection, instances, benchmarks, MILP, fairness frontier, sensitivity analyses |
| `src/make_instance.py` | Builds small discretized instances (`r, p, g, d`, users, `G`) from the cleaned jobs |
| `src/heuristics.py` | FCFS / SJF / EDF list-scheduling simulator |
| `src/milp.py` | Time-indexed MILP in Gurobi, with fairness penalty / cap |
| `src/metrics.py` | Flow, wait, utilization, worst user wait, Jain index; schedule feasibility check |
| `tests/test_toy.py` | Toy example from the report (FCFS 24, SJF 21, EDF 22, MILP 19) |
| `data/instances/` | The instances used in `main.ipynb` (CSV, first line = parameters) |
| `data/results/` | Result tables and the frontier figure |

## Running

1. `pip install pandas pyarrow matplotlib gurobipy pytest`
2. Gurobi: instances above 2,000 variables need a license (free academic WLS license; put `gurobi.lic` in your home folder).
3. Run `data.ipynb` once (downloads the trace; raw and processed data are not committed), then `main.ipynb`
   (about 25 minutes, mostly the fairness sweep and the 1-minute-slot runs).
4. Tests: `python -m pytest tests`

## Adaptive scheduling

Run `python -m src.compare_adaptive` from the repository root to replay the 12 committed P100 instances and write `data/results/adaptive.csv`. Section 8 of `main.ipynb` displays the table.

At each arrival or completion, the dispatcher sees only the released queue, the remaining durations of running jobs, and the fixed GPU capacity. It solves the base flow-time MILP, commits current starts, and reconsiders waiting jobs at the next event. Each job's duration and GPU demand are known at submission. Each queue solve uses one Gurobi thread and requires an optimal solution. Equal-cost plans can dispatch different jobs and may perform differently on later arrivals.

The comparison reruns SJF and uses the saved offline optima from `data/results/milp.csv`. All three methods use the same jobs and capacity. The 12 instances share one trace window.
