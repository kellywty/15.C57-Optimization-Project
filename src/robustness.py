"""Robustness of the MILP-vs-heuristics comparison over trace windows and random seeds.

Grid
  windows    T0 = 5385600 (the main window), 4737600, 4809600: the three busiest 4-hour P100 windows that
             pass main.ipynb's filter (users >= 10, median_p_min >= 10, top_user_share <= 0.25);
             check_windows() re-checks this with busy_windows().
  seeds      0..9 (make_instance(..., sample="random", seed=seed))
  n          50, 75, and 100 for windows with at least 100 candidate jobs. For one (window, seed) the
             instances of different n are NESTED samples (pandas draws a prefix of one permutation),
             so they are not independent replications.
  rho        target 0.8, 1.0, 1.2;  delta_min = 5, kappa = 2.
Methods      FCFS, SJF, EDF (heuristics.run_all), FCFS_BF (backfill.fcfs_backfill) and the base MILP
             (lam = 0, 300 s limit, threads = THREADS, Gurobi Seed = GRB_SEED). If the MILP hits the time limit
             its incumbent is kept and the row is flagged (milp_time_limit = True).
"Best heuristic" is the best of FCFS / SJF / EDF by average flow, as in main.ipynb and milp.csv;
FCFS_BF is reported separately (gain_vs_fcfs_bf_pct).

Usage (from the repository root)
  python -m src.robustness run [--window T0 ...]   solve, checkpointing to data/interim/robustness/
  python -m src.robustness summarize               write data/results/robustness_raw.csv and _summary.csv
Running one process per window (each with THREADS Gurobi threads) parallelises the grid. Finished rows
are skipped on a rerun.
"""
import argparse
import time

import numpy as np
import pandas as pd
from scipy import stats

from src.backfill import RULE as BF, run_all_bf
from src.make_instance import ROOT, busy_windows, load_jobs, make_instance
from src.metrics import evaluate
from src.milp import solve_milp

WINDOWS = [5385600, 4737600, 4809600]
SEEDS = list(range(10))
NS = [50, 75, 100]
RHOS = [0.8, 1.0, 1.2]
DELTA_MIN, KAPPA, WINDOW_HOURS, GPU_TYPE = 5, 2.0, 4, "P100"
TIME_LIMIT = 300
THREADS = 2
GRB_SEED = 0
HEURISTICS = ["FCFS", "SJF", "EDF"]
METHODS = ["FCFS", BF, "SJF", "EDF", "MILP"]
KEY = ["window", "seed", "n", "rho_target"]

RESULTS = ROOT / "data" / "results"
CKPT = ROOT / "data" / "interim" / "robustness"


def check_windows(jobs):
    """busy_windows rows of WINDOWS; asserts each passes main.ipynb's filter, and that they are the top 3."""
    busy = busy_windows(jobs, gpu_type=GPU_TYPE, window_hours=WINDOW_HOURS)
    ok = busy[(busy.users >= 10) & (busy.median_p_min >= 10) & (busy.top_user_share <= 0.25)]
    assert list(ok.index[:3]) == WINDOWS, f"top filtered windows are {list(ok.index[:3])}"
    return ok.loc[WINDOWS]


def gain(milp, ref):
    """% reduction in average flow of the MILP relative to ref."""
    return (1 - milp / ref) * 100


def solve_one(inst, meta, window, seed, n, rho):
    G = meta["G"]
    row = dict(window=window, seed=seed, n=meta["n"], n_requested=n, rho_target=rho, G=G,
               rho_actual=meta["rho"], users=meta["users"])
    flows = {}
    for rule, S in run_all_bf(inst, G).items():
        m = evaluate(inst, G, S)
        flows[rule] = m["total_flow"]
        row.update({f"{rule}_{k}": m[k] for k in ("avg_flow", "max_user_wait", "jain")})
    res = solve_milp(inst, G, lam=0, time_limit=TIME_LIMIT, threads=THREADS, grb_params={"Seed": GRB_SEED})
    m = evaluate(inst, G, res["S"])
    row.update({f"MILP_{k}": m[k] for k in ("avg_flow", "max_user_wait", "jain")})
    best = min(flows[h] for h in HEURISTICS)
    row.update(
        milp_status={2: "optimal", 9: "time limit"}.get(res["status"], str(res["status"])),
        milp_time_limit=res["status"] == 9, milp_runtime_s=round(res["runtime"], 3), milp_gap=res["gap"],
        milp_n_vars=res["n_vars"], milp_warm=res["warm"],
        best_heuristic="=".join(h for h in HEURISTICS if flows[h] == best),
        best_heur_avg_flow=best / meta["n"],
        sjf_best=flows["SJF"] == best, edf_best=flows["EDF"] == best, fcfs_best=flows["FCFS"] == best,
        milp_strictly_better=m["total_flow"] < best,
        gain_vs_fcfs_pct=gain(m["avg_flow"], row["FCFS_avg_flow"]),
        gain_vs_best_heur_pct=gain(m["avg_flow"], best / meta["n"]),
        gain_vs_fcfs_bf_pct=gain(m["avg_flow"], row[f"{BF}_avg_flow"]),
    )
    return row


def run(windows):
    jobs = load_jobs()
    info = check_windows(jobs)
    print(info.to_string(), flush=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    for window in windows:
        path = CKPT / f"raw_{window}.csv"
        done = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=KEY)
        done_keys = set(map(tuple, done[KEY].to_numpy().tolist()))
        rows = done.to_dict("records")
        for seed in SEEDS:
            for n in NS:
                if n > info.loc[window, "jobs"]:
                    continue      # fewer candidate jobs than n: this window has no n-job instance
                for rho in RHOS:
                    if (window, seed, n, rho) in done_keys:
                        continue
                    inst, meta = make_instance(jobs, window, window_hours=WINDOW_HOURS, n=n, gpu_type=GPU_TYPE,
                                               delta_min=DELTA_MIN, kappa=KAPPA, target_rho=rho,
                                               sample="random", seed=seed)
                    t = time.time()
                    row = solve_one(inst, meta, window, seed, n, rho)
                    rows.append(row)
                    pd.DataFrame(rows).to_csv(path, index=False)
                    print(f"{window} seed={seed} n={n} rho={rho} G={row['G']} {row['milp_status']} "
                          f"{time.time() - t:.1f}s gain_best={row['gain_vs_best_heur_pct']:.2f}%", flush=True)


def ci(x):
    """Mean and 95% t-interval of x (NaN interval with one value)."""
    x = np.asarray(x, dtype=float)
    k, mean = len(x), x.mean()
    if k < 2:
        return mean, np.nan, np.nan
    half = stats.t.ppf(0.975, k - 1) * x.std(ddof=1) / np.sqrt(k)
    return mean, mean - half, mean + half


def summarize_group(df):
    out = {"n_reps": len(df), "milp_time_limit_hits": int(df.milp_time_limit.sum())}
    cols = ["gain_vs_fcfs_pct", "gain_vs_best_heur_pct", "gain_vs_fcfs_bf_pct"] + [f"{m}_avg_flow" for m in METHODS]
    for c in cols:
        out[f"{c}_mean"], out[f"{c}_ci_lo"], out[f"{c}_ci_hi"] = ci(df[c])
    for c in ("sjf_best", "edf_best", "fcfs_best", "milp_strictly_better"):
        out[f"share_{c}"] = df[c].mean()
    return pd.Series(out)


def summarize():
    raw = pd.concat([pd.read_csv(p) for p in sorted(CKPT.glob("raw_*.csv"))], ignore_index=True)
    raw["window"] = pd.Categorical(raw.window, WINDOWS, ordered=True)
    raw = raw.sort_values(KEY, ignore_index=True)
    raw["window"] = raw.window.astype(int)
    expected = sum(len(SEEDS) * len(RHOS) for w in WINDOWS for n in NS)
    if len(raw) != expected:
        print(f"WARNING: {len(raw)} rows, expected {expected} (some windows may have < 100 jobs, or runs unfinished)")
    raw.to_csv(RESULTS / "robustness_raw.csv", index=False, float_format="%.6g")

    parts = []
    for name, by in (("window_rho", ["window", "rho_target"]), ("rho", ["rho_target"]),
                     ("rho_n", ["rho_target", "n"]), ("all", [])):
        g = (raw.groupby(by).apply(summarize_group, include_groups=False).reset_index() if by
             else summarize_group(raw).to_frame().T)
        parts.append(g.assign(grouping=name))
    summary = pd.concat(parts, ignore_index=True)
    front = ["grouping", "window", "rho_target", "n", "n_reps", "milp_time_limit_hits"]
    summary = summary[front + [c for c in summary.columns if c not in front]]
    summary.to_csv(RESULTS / "robustness_summary.csv", index=False, float_format="%.6g")

    hits = raw[raw.milp_time_limit]
    print(f"{len(raw)} rows; MILP time-limit hits: {len(hits)}")
    if len(hits):
        print(hits[KEY + ["G", "milp_gap", "milp_runtime_s"]].to_string(index=False))
    show = ["grouping", "window", "rho_target", "n", "n_reps", "gain_vs_best_heur_pct_mean",
            "gain_vs_best_heur_pct_ci_lo", "gain_vs_best_heur_pct_ci_hi", "share_milp_strictly_better"]
    print(summary[show].round(2).to_string(index=False))
    return raw, summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "summarize"])
    ap.add_argument("--window", type=int, nargs="*", default=WINDOWS)
    a = ap.parse_args()
    run(a.window) if a.cmd == "run" else summarize()
