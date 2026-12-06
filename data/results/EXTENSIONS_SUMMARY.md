# Extensions: robustness, tie-breaking, FCFS with backfilling, figures

All runs:
- Use the trace rebuilt by `data.ipynb`. It gives 681,508 jobs, the same as the notebook. The 12 saved instances rebuild from it byte-for-byte (apart from `wait_obs`).
- Use Gurobi 13.0.3 (academic license).
- Give each MILP a 300 s time limit and fix the Gurobi `Seed` to 0.
- Sample instances with `make_instance(..., sample="random", seed=s)`.

Gains are % reductions in **average flow time**: (1 − MILP / reference) × 100. Brackets give a 95% t-interval over replications.

**Best heuristic** means the best of FCFS, SJF and EDF, as in `milp.csv`. FCFS_BF is reported separately.

## 1. Robustness over windows and seeds (`robustness_raw.csv`, `robustness_summary.csv`)

**Grid**

| Setting | Values |
|---|---|
| Windows | T0 = 5385600 (main), 4737600, 4809600 |
| Seeds | 0–9 |
| n | 50, 75, 100 (every window has ≥ 100 candidates: 227 / 198 / 138) |
| ρ target | 0.8, 1.0, 1.2 |
| Δ, κ | Δ = 5, κ = 2 |
| Instances | **270** |

`busy_windows` confirms these are the top three windows that pass the notebook's filter.

**MILP time-limit hits: none.** All 270 MILPs solved to optimality (median 0.9 s, max 42 s).

**Pooled over windows and n**

| Group | Reps | MILP vs FCFS | MILP vs FCFS_BF | MILP vs best heuristic | MILP strictly better | SJF best | EDF best |
|---|---|---|---|---|---|---|---|
| ρ 0.8 | 90 | 45.5 [42.7, 48.4] | 35.9 [33.1, 38.7] | 12.1 [9.9, 14.3] | 99% | 80% | 38% |
| ρ 1.0 | 90 | 55.9 [53.4, 58.4] | 41.3 [38.0, 44.5] | 12.4 [10.2, 14.7] | 99% | 84% | 22% |
| ρ 1.2 | 90 | 60.7 [58.3, 63.1] | 40.4 [36.7, 44.1] | 10.8 [8.9, 12.8] | 99% | 90% | 16% |
| all | 270 | 54.1 [52.4, 55.7] | 39.2 [37.3, 41.1] | 11.8 [10.6, 13.0] | 99% | 85% | 25% |

"SJF best" and "EDF best" count ties for both, so they can sum to more than 100%. SJF and EDF tie in 28 of 270 cases. FCFS was best once.

**By window (pooled over n)**

| Window | ρ | MILP vs FCFS | MILP vs FCFS_BF | MILP vs best heuristic | MILP strictly better |
|---|---|---|---|---|---|
| 5385600 (main) | 0.8 | 46.7 [44.0, 49.5] | 39.2 [36.2, 42.1] | 9.0 [7.3, 10.8] | 100% |
| 5385600 (main) | 1.0 | 56.6 [54.8, 58.5] | 50.1 [47.9, 52.3] | 9.4 [7.9, 10.9] | 100% |
| 5385600 (main) | 1.2 | 61.0 [58.8, 63.3] | 52.3 [49.7, 54.9] | 9.3 [7.9, 10.8] | 100% |
| 4737600 | 0.8 | 36.6 [32.5, 40.8] | 27.6 [23.0, 32.1] | 20.7 [15.9, 25.5] | 97% |
| 4737600 | 1.0 | 49.6 [44.8, 54.4] | 33.2 [27.4, 39.0] | 20.6 [15.1, 26.1] | 97% |
| 4737600 | 1.2 | 58.0 [52.5, 63.4] | 29.8 [23.4, 36.2] | 16.6 [11.4, 21.7] | 97% |
| 4809600 | 0.8 | 53.3 [47.4, 59.1] | 41.0 [35.2, 46.7] | 6.6 [4.5, 8.8] | 100% |
| 4809600 | 1.0 | 61.5 [56.7, 66.2] | 40.5 [33.9, 47.0] | 7.4 [5.9, 8.9] | 100% |
| 4809600 | 1.2 | 63.2 [58.9, 67.5] | 39.1 [32.2, 46.0] | 6.6 [5.2, 8.0] | 100% |

**Average flow time (slots of 5 min), pooled over windows and n**

| ρ | FCFS | FCFS_BF | SJF | EDF | MILP |
|---|---|---|---|---|---|
| 0.8 | 10.49 [9.81, 11.17] | 8.68 [8.23, 9.12] | 6.13 [5.96, 6.30] | 6.19 [6.01, 6.38] | 5.32 [5.18, 5.46] |
| 1.0 | 15.19 [14.24, 16.13] | 11.40 [10.69, 12.11] | 7.25 [7.00, 7.49] | 7.45 [7.19, 7.72] | 6.25 [6.05, 6.46] |
| 1.2 | 19.20 [18.08, 20.31] | 13.13 [12.07, 14.20] | 7.98 [7.68, 8.27] | 8.36 [8.02, 8.70] | 7.05 [6.78, 7.31] |

The summary CSV also has rows grouped by (ρ, n), which figure (b) plots, and an "all" row.

**Caveats on the intervals**
- **Nested samples.** For one (window, seed), the n = 50 instance is a subset of the n = 75 instance, which is a subset of the n = 100 instance. All ρ levels also share the same jobs. So the 270 rows are not independent, and the row-level intervals above are somewhat too narrow. A cluster-level check treats each (window, seed) as one replication, averaging within it first (30 clusters). It gives 11.8 [9.2, 14.4] overall, and 12.1 [9.1, 15.2] / 12.4 [9.3, 15.6] / 10.8 [8.5, 13.1] for ρ = 0.8 / 1.0 / 1.2. The intervals are about twice as wide, but the conclusion is unchanged.
- **Duplicate instances.** In 26 rows, two ρ targets give the same G (because G is rounded up to at least max g). Those rows are the same instance counted twice; they are kept in the CSVs as generated. Dropping them (244 rows) gives 11.7 [10.5, 13.0] overall.

## 2. Deterministic tie-breaking for the adaptive scheduler (`adaptive_tiebreak.csv`, `adaptive_tiebreak_check.csv`)

**New options (defaults unchanged)**
- `solve_milp(..., tiebreak_eps=None, tiebreak_weights=None, grb_params=None)`
- `adaptive_schedule(inst, G, tiebreak=False, grb_params=None)`

**How the secondary term works**
- The term is eps · Σ_{waiting j} w_j · t · x_jt.
- `tiebreak_eps="auto"` sets eps = 1/(B+1), where B = Σ_j w_j · last_j is the largest value the sum can take (`milp.tiebreak_bound`).
- The code asserts eps · B < 1 and requires λ = 0. With λ = 0 the primary objective is an integer, so the term only chooses among plans with equal total flow.

**Two deviations from the spec, both needed for it to work:**
1. **Weights.** With w_j = p_j, as specified, the term starts *long* jobs first, not short ones. Plans with equal total flow have equal Σ t_j, and the rearrangement inequality then pairs large p with small t. The adaptive scheduler therefore uses rank weights instead. The shortest waiting job gets weight m (the queue length) and the longest gets 1, which gives the intended "short jobs earlier". `solve_milp` keeps w = p as its default.
2. **Identical jobs.** w = p cannot separate identical jobs (same p and g) from different users. With w = p, P100_n100_rho0.8 still gave different schedules under the two seeds, with these jobs swapped. The rank weights break such ties by queue position (first come, first served), so every weight is distinct.

**Checks**
- Each of the 12 instances was run twice with `threads=1`: once with Gurobi Seed 0 and once with Seed 12345. **The tie-broken schedules are identical on all 12.**
- The original scheduler (no tie-break) reproduces `adaptive.csv` exactly with the default seed.
- With Seed 12345 the original scheduler's schedule changes on **9 of 12** instances, and its average flow changes on 6 of them (marked †). For example, P100_n50_rho1.0 goes from 5.10 to 4.92 and P100_n75_rho1.0 from 6.16 to 6.39.

**Average flow time (slots)**

| Instance | SJF | Offline MILP | Adaptive, original (seed 0 / seed 12345) | Adaptive, tie-broken | Tie-broken vs SJF |
|---|---|---|---|---|---|
| P100_n50_rho0.5 | 3.70 | 3.62 | 3.74 / 3.74 | 3.70 | +0.0% |
| P100_n50_rho0.8 | 4.34 | 4.22 | 4.90 / 4.90 | 4.68 | +7.8% |
| P100_n50_rho1.0 | 4.94 | 4.78 | 5.10 / 4.92 † | 5.12 | +3.6% |
| P100_n50_rho1.2 | 6.32 | 5.64 | 6.14 / 6.14 | 6.12 | −3.2% |
| P100_n75_rho0.5 | 4.16 | 4.15 | 4.21 / 4.21 | 4.16 | +0.0% |
| P100_n75_rho0.8 | 5.00 | 4.77 | 5.00 / 4.99 † | 4.96 | −0.8% |
| P100_n75_rho1.0 | 6.15 | 5.61 | 6.16 / 6.39 † | 5.99 | −2.6% |
| P100_n75_rho1.2 | 7.84 | 7.31 | 8.05 / 8.00 † | 8.13 | +3.7% |
| P100_n100_rho0.5 | 4.20 | 4.19 | 4.21 / 4.21 | 4.19 | −0.2% |
| P100_n100_rho0.8 | 5.91 | 5.36 | 5.78 / 5.78 | 5.83 | −1.4% |
| P100_n100_rho1.0 | 7.27 | 6.76 | 7.27 / 7.23 † | 7.20 | −1.0% |
| P100_n100_rho1.2 | 8.72 | 8.32 | 8.95 / 8.99 † | 8.74 | +0.2% |

**Tie-broken adaptive vs SJF: worse on 4, equal on 2, better on 6 instances.** The mean is +0.5% (positive means worse than SJF). The original scheduler with seed 0 was worse on 8, equal on 2 and better on 2.

The online scheduler stays within a few percent of SJF either way. The size and sign of its difference from SJF depend on which equally optimal plan is chosen at each event, so treat it as "about SJF", not as a clear gain.

## 3. FCFS with backfilling (`fcfs_backfill.csv`; `src/backfill.py`)

FCFS_BF sorts the queue by release time (ties by index) and starts every job that fits. It is `list_schedule(key="r", strict=False)`. It gives the same start slots as EDF with κ = 0 (deadlines d = r) on the toy, on all 12 saved instances and on all 270 robustness instances.

**Toy instance (G = 4):** FCFS_BF starts A 0, B 5, C 1, D 8. Total flow is **22**, the same as EDF with κ = 2. FCFS gives 24, SJF 21 and the MILP 19.

**Average flow time (slots); MILP from `milp.csv`**

| Instance | FCFS | FCFS_BF | SJF | EDF | MILP | MILP vs FCFS_BF | MILP vs best heuristic |
|---|---|---|---|---|---|---|---|
| P100_n50_rho0.5 | 3.88 | 3.86 | 3.70 | 3.70 | 3.62 | 6.2% | 2.2% |
| P100_n50_rho0.8 | 9.06 | 8.60 | 4.34 | 4.34 | 4.22 | 50.9% | 2.8% |
| P100_n50_rho1.0 | 13.30 | 12.24 | 4.94 | 4.96 | 4.78 | 60.9% | 3.2% |
| P100_n50_rho1.2 | 19.78 | 9.62 | 6.32 | 6.76 | 5.64 | 41.4% | 10.8% |
| P100_n75_rho0.5 | 4.27 | 4.25 | 4.16 | 4.16 | 4.15 | 2.5% | 0.3% |
| P100_n75_rho0.8 | 7.71 | 7.68 | 5.00 | 5.00 | 4.77 | 37.8% | 4.5% |
| P100_n75_rho1.0 | 12.80 | 12.79 | 6.15 | 5.93 | 5.61 | 56.1% | 5.4% |
| P100_n75_rho1.2 | 21.31 | 19.60 | 7.84 | 8.44 | 7.31 | 62.7% | 6.8% |
| P100_n100_rho0.5 | 4.21 | 4.21 | 4.20 | 4.20 | 4.19 | 0.5% | 0.2% |
| P100_n100_rho0.8 | 9.69 | 9.43 | 5.91 | 5.91 | 5.36 | 43.2% | 9.3% |
| P100_n100_rho1.0 | 15.96 | 14.54 | 7.27 | 7.33 | 6.76 | 53.5% | 7.0% |
| P100_n100_rho1.2 | 22.35 | 21.24 | 8.72 | 9.78 | 8.32 | 60.8% | 4.6% |

On these 12 main-window instances, backfilling helps FCFS only a little: a median of 4% (mean 7.5%). The exception is P100_n50_rho1.2, where it cuts FCFS's flow by 51%. These 12 understate backfilling, though: three are at ρ = 0.5, where there is almost no queue, and the main window is where backfilling helps least. Use the 270-instance numbers below for the report.

**On the 270 robustness instances** (`backfill_robustness.csv`, from `python -m src.robustness backfill`; no re-solving), backfilling cuts FCFS's average flow by a median of **16.4%** (mean 22.3%). It still closes less than half of the FCFS-to-MILP gap, while SJF closes about 90%. Gap closed = (FCFS − rule) / (FCFS − MILP), computed from the mean flows, as in the report's Table 3.

| Group | Instances | FCFS_BF vs FCFS (median) | Gap closed by FCFS_BF | Gap closed by SJF |
|---|---|---|---|---|
| ρ 0.8 | 90 | 11.6% | 35% | 84% |
| ρ 1.0 | 90 | 16.9% | 42% | 89% |
| ρ 1.2 | 90 | 23.0% | 50% | 92% |
| window 4737600 | 90 | 18.6% | 57% | 77% |
| window 4809600 | 90 | 26.7% | 52% | 95% |
| window 5385600 (main) | 90 | 10.4% | 26% | 92% |
| all | 270 | 16.4% | 44% | 90% |

FCFS's main problem is still ordering (long jobs ahead of short ones), not just a blocked head of the queue.

Backfilling does not improve fairness either. FCFS_BF's worst user waits about as long as FCFS's or longer, for example 39.0 vs 31.5 slots on P100_n100_rho1.2. The CSV also has `max_user_wait` and `jain` for every method.

## 4. Figures (`data/results/figures/`, 300 dpi)

| File | Shows |
|---|---|
| `gantt_real_instance.png` | P100_n50_rho1.0 on G = 6 GPUs under FCFS (total flow 665) and the MILP (239), on a shared time axis. Bar height = GPUs used; colour = job duration. Rows were checked for overlaps, and `check_schedule` passes. |
| `gain_vs_load.png` | MILP % gain vs the best heuristic (left) and vs FCFS_BF (right) against target ρ. One line per n; means over 3 windows × 10 seeds, with 95% CIs. |
| `arrivals_window.png` | 10-minute histogram of submissions in the main window: all 227 candidates, with the n = 100 (seed 0) sample overlaid. 92% of candidates arrive in the first 2 h. |
| `fairness_frontier_ci.png` | λ ∈ {0, 1, 2, 5, 10, 20, 50, 100} frontier for n = 50, ρ = 1.0, seeds 0–4 in the main window. One faint line per seed, the mean frontier, and heuristic means. Data in `fairness_lambda_seeds.csv`; all 40 solves optimal. |

The mean frontier goes from λ = 0 (avg flow 6.49, worst user 19.7 slots) to λ = 10 (6.93, 11.8) to λ = 100 (9.07, 7.6). SJF averages 7.06 and 25.6, so a moderate λ is both faster and fairer than SJF on average.

## 5. What changed relative to the single-window results

- **The MILP's gain over the best heuristic holds up, and is larger on average than the single-window numbers suggested.**
  - Pooled over 270 instances, it is **11.8% [10.6, 13.0]**, or [9.2, 14.4] with the cluster-level interval.
  - The MILP is strictly better than the best heuristic in **267 of 270** instances. In the other 3 it ties.
  - The old table (seed 0, main window, ρ ≥ 0.8) gave 2.8–10.8%, with a mean of 6.0%. Seed 0 was one of the least favourable seeds: the 10 seeds' mean gains in the main window range from 5.3% to 13.5%, with an average of 9.3%.
- **The gain depends on the window more than on ρ or n.**
  - Main window: about 9%, with tight intervals (±1.5 points).
  - 4809600: about 7% (±1.5–2 points).
  - 4737600: 17–21%, with wide intervals (±5 points) and single instances up to 50%. That window has a few 8-GPU jobs on 8–10-GPU clusters. The greedy rules start a wide job as soon as it fits, which blocks almost the whole cluster while dozens of 1-GPU jobs queue. The MILP holds the wide jobs back.
  - Without 4737600, the pooled gain is 8.1% [7.4, 8.7].
- **ρ effect.** Pooled over windows, the gain over the best heuristic barely changes with ρ (12.1 / 12.4 / 10.8%), and the intervals overlap. The gain over FCFS clearly grows with load (46 → 56 → 61%).
- **n effect.** The old table suggested that the gain behaves non-monotonically in n and ρ. With replication, no clear pattern is left; the (ρ, n) intervals are ±3–5 points and overlap (figure b). Against FCFS_BF, the gain grows with n (about 30% at n = 50 to about 50% at n = 100).
- **SJF is usually, but not always, the best heuristic:** 85% of cases (ties included), vs 25% for EDF. EDF wins more often at low load (38% at ρ = 0.8 vs 16% at ρ = 1.2).
- **Adaptive (online) scheduler.** The original results depended on which equally optimal plan Gurobi returned: 9 of 12 schedules change with the seed. With tie-breaking they are reproducible. Adaptive is roughly level with SJF: 6 better, 2 equal, 4 worse, mean +0.5%.
- **FCFS_BF** is a stronger baseline than strict FCFS, but still far behind SJF and EDF. The MILP's gain over it is 39% [37, 41] pooled.

## 6. Files created or changed

**Changed (new optional arguments; defaults reproduce the old behaviour, checked against `adaptive.csv` and `milp.csv`; all existing tests pass)**
- `src/milp.py`: adds `tiebreak_eps`, `tiebreak_weights`, `grb_params`, and `tiebreak_bound()`.
- `src/adaptive.py`: `adaptive_schedule` and `_dispatch` gain `tiebreak` and `grb_params`.

**New code**
- `src/robustness.py`: Task 1. `python -m src.robustness run [--window T0]`, then `python -m src.robustness summarize`; `python -m src.robustness backfill` writes `backfill_robustness.csv` from `robustness_raw.csv`. Checkpoints go to `data/interim/robustness/`, which is gitignored.
- `src/backfill.py`: Task 3. FCFS_BF, the EDF(κ = 0) check, and `fcfs_backfill.csv`.
- `src/compare_adaptive_tiebreak.py`: Task 2.
- `src/fairness_seeds.py`: on the same five samples, `python -m src.fairness_seeds sweep` (λ sweep, figure (d)) and `python -m src.fairness_seeds cap` (cap comparison, `fairness_cap_seeds.csv`).
- `src/figures.py`: all four figures (`python -m src.figures [gantt|gain|arrivals|frontier]`).
- `tests/test_extensions.py`: 5 tests (backfill, eps bound, tie-break determinism).

**New results**
- `data/results/robustness_raw.csv`
- `data/results/robustness_summary.csv`
- `data/results/backfill_robustness.csv`
- `data/results/adaptive_tiebreak.csv`
- `data/results/adaptive_tiebreak_check.csv`
- `data/results/fcfs_backfill.csv`
- `data/results/fairness_lambda_seeds.csv`
- `data/results/fairness_cap_seeds.csv`
- `data/results/EXTENSIONS_SUMMARY.md`

**New figures**
- `data/results/figures/gantt_real_instance.png`
- `data/results/figures/gain_vs_load.png`
- `data/results/figures/arrivals_window.png`
- `data/results/figures/fairness_frontier_ci.png`

**Generated, gitignored, not committed:** `data/raw/`, `data/interim/` and `data/processed/`, from running `data.ipynb`'s code. The notebook file itself was not modified.

No existing results file, instance CSV or notebook was modified.

## 7. Cap comparison on the five fairness samples (`fairness_cap_seeds.csv`)

Same five samples as the λ sweep: main window, n = 50, target ρ = 1.0, seeds 0–4. For each rule, the MILP minimizes total flow (λ = 0) with the worst-user average wait capped at that rule's own value on the same sample. All 20 solves are optimal (under 1.3 s each). This replaces the single-instance `fairness_cap.csv` (100-job instance) for the report, so that the report's fairness table and frontier use the same instances.

**Means over the five samples, in minutes (slots × 5); reduction = mean of per-sample reductions, with the range in brackets**

| Rule | Cap | Rule mean flow | Capped MILP mean flow | MILP worst-user wait | Flow reduction |
|---|---|---|---|---|---|
| FCFS | 105.0 | 78.1 | 32.6 | 85.4 | 58.4% [50.9, 64.4] |
| FCFS_BF | 150.0 | 61.1 | 32.5 | 98.2 | 46.8% [38.8, 60.9] |
| SJF | 128.0 | 35.3 | 32.5 | 98.1 | 7.7% [3.2, 12.8] |
| EDF | 138.0 | 37.2 | 32.5 | 98.4 | 11.9% [3.6, 20.9] |

**The cap binds in only 1 of 20 cases** (seed 4, FCFS cap). On these samples the efficiency-only MILP's worst-user wait is never higher than SJF's or EDF's (equal on 3 samples, lower on 2), so imposing their fairness level costs nothing. The table therefore shows that the efficiency-only MILP matches or beats SJF and EDF on both measures here, not that the cap is needed to reach their fairness.

On the nine main-window instances with ρ ≥ 0.8, by contrast, the efficiency-only MILP leaves the worst user waiting longer than the fairest of FCFS / SJF / EDF on 5 of 9 (`fcfs_backfill.csv`). So whether the efficiency-only MILP is less fair than a rule depends on the instance; the λ penalty lowers worst-user wait in both sets.
