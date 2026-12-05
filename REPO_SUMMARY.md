# Repository review: GPU Job Scheduling Under Resource Constraints

Read-only review of commit `4034ee0` (2026-12-05). The only file added is this one; nothing else was edited.

> **Note on scope.** The request was cut off partway through section 2 ("How are …"). Sections 1 and 2 follow the
> request. Section 2 also answers the questions that the cut-off sentence most likely asked (instance construction,
> discretization, deadlines and G). Sections 3 and 4 (correctness/consistency findings, and what could not be run)
> were added as defaults. Tell me the missing questions and I will add them.

**How it was checked**

| Check | Result |
|---|---|
| Raw trace / `data/processed/jobs_clean.parquet` | **Not present** (gitignored, ~760 MB download). `data.ipynb` was not re-run, and `main.ipynb` cannot run end to end without it (cell 2 calls `load_jobs()`). Reviewed from code and saved outputs. |
| Gurobi | `~/gurobi.lic` exists, but **`gurobipy` is not installed** in any Python on this machine (system 3.13, Homebrew 3.11, `~/.venv`). The Gurobi code paths and `tests/test_toy.py`'s MILP tests were not run. `pytest` is not installed either. |
| Heuristics + metrics, from the committed instances | **Re-run.** `benchmarks.csv` and `kappa.csv` reproduce exactly (max diff 1e-16). The toy test (FCFS 24 / SJF 21 / EDF 22, same start slots) passes. The best-heuristic column and `G` in `heterogeneity.csv` reproduce exactly. Instance meta (`rho`, `horizon_ub`, `users`, `d = r + ceil(2p)`) agrees with the job rows in all 12 files. |
| MILP values | **Independently re-solved** with an open-source solver (HiGHS via `scipy.optimize.milp`) using my own build of the same model. Results are in §3.1. Every value checked matches Gurobi's saved output. |

---

## 1. What each notebook does

### `data.ipynb` (16 cells): raw trace to `jobs_clean`

| Cell | What it does | Reads | Writes |
|---|---|---|---|
| 0 (md) | Table that maps model parameters to trace columns (r, user, status, g, p, GPU type, observed wait). | | |
| 1 | Imports. Sets up `data/raw`, `data/interim`, `data/processed` under `Path.cwd()` (so it **must be run from the repo root**). Defines the download URL, SHA-256 per table and the header-less column names for the job, task and instance tables. | | creates folders |
| 2–3 | Downloads `pai_job_table`, `pai_task_table`, `pai_instance_table` `.tar.gz` if missing and verifies SHA-256 (all "OK" in the saved output). | network | `data/raw/*.tar.gz` |
| 4 | `read_table(name)`: reads the single CSV inside a `.tar.gz` without extracting it. | | |
| 5–6 | Job table: 1,055,501 jobs and 1,433 users. Keeps `status == "Terminated"` with non-null `start_time` (732,355 jobs). Renames `start_time` to `submit_time`. | job table | |
| 7–8 | Task table (1,261,050 tasks): GPUs per task = `inst_num * ceil(plan_gpu/100)`. Sums them per job into `g`, plus `g_frac`, `n_tasks`, `plan_cpu`, `plan_mem`. `gpu_type` = the `|`-joined distinct types of the job's GPU-using tasks. | task table | |
| 9–10 | Instance table (streamed in 2M-row chunks): per job, `inst_start = min(start)`, `inst_end = max(end)`, instance counts, Terminated count and missing-end count. Cached. | instance table | `data/interim/instance_by_job.parquet` |
| 11–12 | Inner-joins the three tables. `p_sec = inst_end - inst_start`, `wait_obs_sec = inst_start - submit_time`. Applies 6 filters (counts in §2). Sorts by `submit_time`. **681,508 jobs.** | | `data/processed/jobs_clean.parquet` and `.csv` |
| 13–14 | Descriptive statistics: GPU types (P100 = 45,383 jobs), distribution of `g` and quantiles of `p` and observed wait. Observed wait has a median of 0.1 min, so the real cluster barely queued. | | |
| 15 | Submissions by hour of day (UTC+8). | | |

No `src/` functions are called. `data.ipynb` is self-contained.

### `main.ipynb` (38 cells): instances, benchmarks, MILP, fairness, sensitivity

`src/` functions used: `make_instance.{load_jobs, busy_windows, make_instance, save_instance, load_instance, vary_demand, INST_DIR}`, `heuristics.{run_all, run_rule, RULES}`, `metrics.evaluate`, `milp.solve_milp`.

| Cell | What it does | src/ calls | Reads → Writes |
|---|---|---|---|
| 0–1 (md) | Pipeline diagram, glossary, and definitions of every instance column and meta field. | | |
| 2 | Imports (autoreload) and loads the cleaned jobs (681,508). | `load_jobs` | `jobs_clean.parquet` |
| 3–5 | Cuts P100 jobs (p ≤ 2 h, g ≤ 8) into 4-hour blocks and picks the busiest block with ≥ 10 users, median job ≥ 10 min and top-user share ≤ 0.25. Result: **T0 = 5,385,600** (227 jobs, 49 users). | `busy_windows` | |
| 6–9 | Walks through one instance (n=50, ρ_target=1.0, G=6, actual ρ=0.882), side by side in seconds and in slots, and shows how G follows from each ρ_target. Writes nothing. | `make_instance` | |
| 10–11 | **Instance grid** n ∈ {50,75,100} × ρ_target ∈ {0.5,0.8,1.0,1.2}, Δ=5, κ=2, seed 0. | `make_instance`, `save_instance` | → `data/instances/P100_n{n}_rho{ρ}.csv` (12 files) |
| 12 | Reads `P100_n50_rho1.0` back and displays it. | `load_instance` | |
| 13–14 | Builds the 4-job toy example from the report (G=4). | `save_instance` | → `data/instances/toy.csv` |
| 15–16 | Explains the rules and metrics. Runs FCFS/SJF/EDF on the toy: 24/21/22. | `load_instance`, `run_all`, `evaluate` | `toy.csv` |
| 17–18 | Runs all 3 rules on all 12 instances. | `run_all`, `evaluate` | → `data/results/benchmarks.csv` |
| 19–20 | Pivots: average flow and % vs FCFS; worst-user wait and Jain index. | | |
| 21–22 | Explains the MILP (with the W^max argument). Solves the toy: 19. | `solve_milp` | |
| 23 | MILP (λ=0, 300 s limit) on all 12 instances. **All optimal, max runtime 2.4 s.** | `solve_milp`, `evaluate` | → `data/results/milp.csv` |
| 24 | Compares the MILP with the heuristics (avg flow; % vs FCFS and vs the best heuristic). | | |
| 25–26 | **λ-penalty frontier** on `P100_n100_rho1.0`, λ ∈ {0,…,1000}. | `run_all`, `solve_milp`, `evaluate` | → `data/results/fairness_lambda.csv` |
| 27 | **Cap variant**: caps Z at each heuristic's own worst-user wait. | `solve_milp(cap=…)` | → `data/results/fairness_cap.csv` |
| 28–29 | Frontier plot: λ path, cap points, heuristics. | | → `data/results/fairness_frontier.png` |
| 30 | Price of fairness: λ ∈ {0,10,100} on the 9 instances with ρ ≥ 0.8. | `solve_milp`, `evaluate` | → `data/results/price_of_fairness.csv` |
| 31–32 | κ sensitivity for EDF (κ ∈ {0.5,1.5,2,4,10}), heuristics only. | `run_rule`, `evaluate` | → `data/results/kappa.csv` |
| 33–34 | Heterogeneous demand: uniform / trace / wide g; G re-chosen per version. | `vary_demand`, `run_all`, `solve_milp` | → `data/results/heterogeneity.csv` |
| 35–36 | Δ ∈ {1,2,5,10} min × n ∈ {50,75,100} at ρ=1.0. **Rebuilds instances from `jobs`** without saving them. | `make_instance`, `run_all`, `solve_milp` | → `data/results/delta_scalability.csv` |
| 37 (md) | "Next steps": robustness over seeds/windows (**not done**) and write-up. | | |

---

## 2. Data pipeline (`data.ipynb` + `src/make_instance.py`)

### How are release time, processing time, GPU demand and user built from the trace?

**Release time r_j.** The job table's `start_time` is taken as the **submission** time (data.ipynb cell 6):
```python
job = job.rename(columns={"start_time": "submit_time", "end_time": "job_end_time"}).drop(columns="status")
```
In the instance it is shifted to the first *sampled* arrival and floored to slots ([make_instance.py:116-117](src/make_instance.py#L116-L117)):
```python
dt = delta_min * 60
r = ((sub.submit_time - sub.submit_time.min()) // dt).astype(int).to_numpy()
```
The saved output is consistent with `start_time` being the submission time: observed wait `inst_start − submit_time` is ≥ 0 for every job except one, with median 0.1 min (cells 12, 14).

**Processing time p_j.** This is the span of the job's instances, which excludes queueing (cell 10 aggregates, cell 12):
```python
inst_start=("start_time", "min"), inst_end=("end_time", "max"), ...
df["p_sec"] = df.inst_end - df.inst_start
```
It is ceiled to slots, with a minimum of 1 ([make_instance.py:118](src/make_instance.py#L118)):
```python
p = np.maximum(1, np.ceil(sub.p_sec / dt)).astype(int).to_numpy()
```

**GPU demand g_j.** `plan_gpu` is a percentage of one GPU. It is rounded **up** per instance and summed over all tasks (cell 8):
```python
task["plan_gpu"] = task.plan_gpu.fillna(0)
task["inst_num"] = task.inst_num.fillna(1)
task["gpus"] = task.inst_num * np.ceil(task.plan_gpu / 100)
...
job_gpu = task.groupby("job_name").agg(g=("gpus", "sum"), ...)
```
The instance uses it unchanged: `g = sub.g.to_numpy()` ([make_instance.py:119](src/make_instance.py#L119)).

**User.** `pai_job_table.user`, passed through unchanged (`"user": sub.user.to_numpy()`, [make_instance.py:128](src/make_instance.py#L128)). Users are the fairness groups.

### Which status and GPU-type filters are used?

*Status* (two levels):
- Job: `job[(job.status == "Terminated") & job.start_time.notna()]` (cell 6). Failed (256,555), Running (62,928) and Waiting (3,663) jobs are dropped.
- Instance: `("all instances Terminated", df.n_inst_ok == df.n_inst)` (cell 12).
- Task `status` is **not** filtered.

*GPU type*:
- Cell 8 sets `gpu_type` from the GPU-using tasks only: `gpu_tasks.groupby("job_name").gpu_type.agg(lambda s: "|".join(sorted(s.dropna().unique())) or "UNKNOWN")`.
- Cell 12 keeps single-type jobs: `("single GPU type", ~df.gpu_type.fillna("|").str.contains("|", regex=False))`.
- The instance keeps one type ([make_instance.py:32-33](src/make_instance.py#L32-L33)):
  ```python
  return jobs[(jobs.gpu_type == gpu_type) & (jobs.p_sec <= max_p_hours * 3600) & (jobs.g <= max_g)]
  ```
  with `gpu_type="P100"`, `max_p_hours=2`, `max_g=8` (main.ipynb cells 4, 11).

All cleaning filters and the counts after each (cell 12 output):

| Filter | Jobs left |
|---|---|
| Terminated, present in all 3 tables | 732,355 |
| `g > 0` | 714,903 |
| instance start/end present, `n_missing_time == 0` | 705,442 |
| all instances Terminated | 682,631 |
| `p_sec > 0` | 682,624 |
| `wait_obs_sec >= 0` | 682,623 |
| single GPU type | **681,508** |

### How are instances built (window, sampling, discretization, deadlines, G)? *(likely the cut-off question)*

- **Window**: the jobs from the `_candidates` filter above, submitted in `[t0, t0 + 4 h)` ([make_instance.py:110](src/make_instance.py#L110)), with `T0 = 5,385,600` from `busy_windows` (main.ipynb cell 5).
- **Sampling**: `sub.sample(n, random_state=seed).sort_values("submit_time")` ([make_instance.py:112](src/make_instance.py#L112)), seed 0. Pandas draws a prefix of one fixed permutation, so the instances are **nested**: the n=50 jobs are a subset of the n=75 jobs, which are a subset of the n=100 jobs (verified on the saved CSVs). All four ρ files for one n have identical jobs and differ only in G.
- **Deadline**: `"d": r + np.ceil(kappa * p).astype(int)` ([make_instance.py:129](src/make_instance.py#L129)), κ = 2. It is synthetic and used only by EDF and `late_frac`.
- **Cluster size**: `G = max(int(g.max()), math.ceil(work / (target_rho * win_slots)))`, with `work = sum(g*p)` in slots and `win_slots = 48` (the full 4 h window) ([make_instance.py:120-123](src/make_instance.py#L120-L123)). The `rho` saved in meta is the actual value `work / (G * win_slots)`.
- **Saved format**: first line `# key=value …` (meta), then the CSV ([make_instance.py:162-170](src/make_instance.py#L162-L170)). `load_instance` casts the values back to numbers.

---

## 3. Correctness and consistency findings

### 3.1 What is correct (verified)

- **Heuristics** ([heuristics.py](src/heuristics.py)) match the documented rules. FCFS is strict with no overtaking. SJF and EDF are greedy and scan the whole queue. Ties break by (key, r, index). Event jumping is correct. The toy results match the report.
- **Metrics** ([metrics.py](src/metrics.py)) match the definitions in main.ipynb cell 15. `check_schedule` is run inside every `evaluate`, so every reported schedule is feasible (release times and capacity).
- **MILP model** ([milp.py](src/milp.py)) matches the formulation in cell 21.
  - The W^max start window ([milp.py:71-75](src/milp.py#L71-L75)) is a valid bound, including with λ>0 (because Z ≥ 0) and with a cap (because the heuristic used must satisfy the cap).
  - The horizon cut `t ≤ H − p_j` is also valid: in any schedule, a fully idle slot after the last release can be removed by shifting the next job earlier, which lowers both flow and every wait.
- **Independent HiGHS re-solve** (my own formulation; 1 fewer variable than Gurobi's count because Gurobi also counts Z):

  | Instance | λ | Saved (Gurobi) | HiGHS |
  |---|---|---|---|
  | toy (full horizon) | 0 | 19 | 19 |
  | toy | 3 | worst user wait drops (test) | 3.5 → 2.5 ✓ |
  | P100_n50_rho0.5 / 0.8 / 1.0 / 1.2 | 0 | 181 / 211 / 239 / 282 | 181 / 211 / 239 / 282 |
  | P100_n50_rho1.2, **full horizon, no W^max** | 0 | 282 | 282 (confirms the W^max cut loses nothing) |
  | P100_n50_rho1.2 | 10 / 100 | 6.16, Z=16 / 6.16, Z=16 | 6.16, Z=16 / 6.16, Z=16 |
  | P100_n50_rho1.0 | 100 | 7.46, Z=7 | 7.46, Z=7 |
  | larger instances | | see §4 | see §4 |

- **Cross-file consistency.** The λ=0 rows in `fairness_lambda.csv` and `price_of_fairness.csv`, the n=*, Δ=5 rows of `delta_scalability.csv`, and the "trace" rows of `heterogeneity.csv` all agree with `milp.csv` (same objective, G, and n_vars where shown). The cap results are consistent with the λ path (cap 20.5 gives avg flow 6.78 and Z=20, the same point as λ=1).

### 3.2 Issues to fix or state in the report (most important first)

1. **ρ labels are nominal, and actual congestion is much higher.**
   - Files and tables are labelled by `rho_target` (0.5/0.8/1.0/1.2), but the actual ρ is lower because G is rounded up. For example, "ρ=1.0" is actually 0.88 / 0.90 / 0.96 for n=50/75/100, and "ρ=1.2" is 1.06 / 1.16 / 1.18 (see the `rho` field in each instance header).
   - ρ is averaged over 48 slots, but **94–97% of the sampled jobs arrive in the first 24 slots** (2 h). The effective load during the busy period is therefore about twice the nominal value.
   - main.ipynb cell 10 mentions front-loading, but the report should give the actual ρ values and quantify this.
2. **All conclusions rest on one window (T0 = 5,385,600) and one seed.** The instances are nested, so n=50/75/100 are not independent replications either. Cell 37 lists robustness over seeds and windows as not done. Either do it or state it as a limitation, especially for the "MILP vs best heuristic" gains of 0.2–10.8% (cell 24), which vary non-monotonically with n and ρ.
3. **Duplicate rows in the heterogeneity experiment.** For n=50, the "uniform" versions at ρ=1.0 and ρ=1.2 both get G=4 (actual ρ 0.911), so they are **the same instance**. `heterogeneity.csv` therefore reports the identical 17.9% gain twice. G also changes a lot between versions (for example uniform 9, trace 11, wide 40 at n=100, ρ=1.0), so "MILP gain grows with heterogeneity" is mixed up with cluster size.
   - The hypothesis is only partly supported. "wide" beats "trace" in 7 of 9 cases, but "uniform" beats "trace" at n=50, ρ 1.0/1.2.
   - In cell 34, the `("MILP gain","mean")` column is computed and then dropped by the `reindex`, so that line has no effect.
   - The cell's saved output is a pandas `Styler`, so the table shows only in Jupyter's HTML view. Use the CSV for the report.
4. **The Δ experiment changes G with Δ.**
   - Ceiling p at coarser Δ inflates `work`, so G is re-chosen: n=50 gets 5/5/6/7 GPUs at Δ=1/2/5/10. The flow minutes across Δ therefore compare different clusters as well as different slot lengths.
   - n=100, Δ=1 hit the 300 s time limit with a 0.27% gap. Its "11.0% gain" uses the incumbent solution, not a proven optimum, so mark it in the report.
5. **Reading the Jain index.** Jain is computed over users' *average waits*. When many users wait 0, the index is low even if no one waits long. That is why the MILP at ρ=0.5 has Jain 0.04 while its worst user waits only 1–6 slots. State this definition clearly, or use worst-user wait as the main fairness metric (as the frontier already does).
6. **Fairness results to describe carefully.**
   - At **low load the base MILP is *less* fair than the heuristics**. Its worst user waits 6 slots vs 2.5–3 for the heuristics at n=50, ρ=0.5, and 5 vs 1.5–2 at n=75, ρ=0.5 (`milp.csv` vs `benchmarks.csv`).
   - In `price_of_fairness.csv`, n=50, ρ=1.2 gives the **same result at λ=10 and λ=100** (avg flow 6.16, Z=16). HiGHS confirms this is real, not a solver artefact: Z cannot go below 16 there.
   - The λ=200 frontier solve took 268 s, close to the 300 s limit. It is optimal, but a slower machine might hit the limit.
7. **Small data-pipeline points** (unlikely to change results, but worth one sentence each in the report):
   - `g` sums `ceil(plan_gpu/100) × inst_num` over **all** tasks. This assumes every task runs at the same time, and it rounds fractional-GPU instances (`g_frac` < `g`) up to whole GPUs.
   - `p_sec` = (last instance end) − (first instance start). It includes any gap between staggered instances.
   - The "instance times present" filter checks `n_missing_time`, which counts only missing `end_time`. A missing `start_time` on one instance is skipped silently by `min` (cell 10/12).
   - `wait_obs` is the real cluster's wait (about 6,500 GPUs). It is a sanity column only and should not be compared with the model's waits.
8. **Stale text and documentation.**
   - main.ipynb cell 21 says larger instances "are reported as `license limit` below", but every instance solved, so the sentence is obsolete.
   - The `solve_milp` docstring ([milp.py:14](src/milp.py#L14)) says the loose horizon is used "with a cap". The code uses it only when *no* heuristic satisfies the cap ([milp.py:74-75](src/milp.py#L74-L75)), which is correct but worded differently.
   - The README mentions only the parquet, but data.ipynb also writes `jobs_clean.csv`.
   - `task_start` (cell 8) is computed but never used.

No bugs were found that would change the reported numbers. Every saved number that could be recomputed was reproduced.

---

## 4. Not run, and why

- **data.ipynb**: needs the ~760 MB raw trace (not on disk), so it was not run. Reviewed from code and saved outputs.
- **main.ipynb end to end**: needs `data/processed/jobs_clean.parquet` (not on disk) and `gurobipy` (not installed), so it was not run. The README estimates about 25 minutes. Instead, everything that depends only on the committed instance CSVs was recomputed (§3.1). Not reproduced: `busy_windows` / T0 selection (cells 4–5), instance generation (cell 11) and the Δ instances (cell 36), all of which need `jobs_clean`.
- **tests/test_toy.py**: `pytest` and `gurobipy` are not installed. The heuristic assertions were re-run by hand and pass, and the MILP assertions were checked with HiGHS (19; worst-user wait 3.5 → 2.5 at λ=3).
- **Larger MILPs with HiGHS**: run on a sample only, not all 12 × λ combinations. All three match Gurobi:

  | Instance | λ | Saved (Gurobi) | HiGHS (time) |
  |---|---|---|---|
  | P100_n75_rho1.2 | 0 | 548 | 548 (14 s) |
  | P100_n100_rho1.0 | 0 | 676, Z=22 | 676, Z=22 (19 s) |
  | P100_n100_rho1.0 | 5 | 701 + 5·12 = 761 | 761, Z=12 (42 s) |
- The cap-variant solves (`fairness_cap.csv`) were not re-solved independently. They are consistent with the λ path (§3.1).
