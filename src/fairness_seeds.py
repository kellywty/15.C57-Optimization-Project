"""Fairness experiments on several random samples of the main window.

Instances: T0 = 5385600, n = 50, target rho = 1.0, delta_min = 5, kappa = 2, seeds 0..4 (sample="random").
Both experiments use exactly these five instances, so Figure 4 (lambda sweep) and Table 4 (cap) match.

  sweep  solve_milp with lam in LAMBDAS, plus the heuristics.
         Writes data/results/fairness_lambda_seeds.csv (one row per seed x method/lambda).
  cap    for each rule (FCFS, FCFS_BF, SJF, EDF), cap the MILP's worst-user average wait Z at that rule's own
         worst-user average wait on the same sample, and minimize total flow (lam = 0), as in main.ipynb's
         single-instance cap comparison. Writes data/results/fairness_cap_seeds.csv (one row per seed x rule).

All MILPs: 300 s limit, THREADS threads, Gurobi Seed 0. Times in the CSVs are in slots (5 minutes).
Run from the repository root: python -m src.fairness_seeds [sweep|cap]   (default: sweep)
"""
import argparse

import pandas as pd

from src.backfill import run_all_bf
from src.make_instance import ROOT, load_jobs, make_instance
from src.metrics import evaluate
from src.milp import solve_milp

T0, N, RHO, SEEDS = 5385600, 50, 1.0, range(5)
LAMBDAS = [0, 1, 2, 5, 10, 20, 50, 100]
TIME_LIMIT, THREADS, GRB_SEED = 300, 4, 0
RESULTS = ROOT / "data" / "results"
STATUS = {2: "optimal", 9: "time limit"}


def instances(jobs=None):
    """Yield (seed, inst, meta) for the five samples."""
    jobs = load_jobs() if jobs is None else jobs
    for seed in SEEDS:
        inst, meta = make_instance(jobs, T0, n=N, delta_min=5, kappa=2.0, target_rho=RHO,
                                   sample="random", seed=seed)
        yield seed, inst, meta


def _solve(inst, G, **kw):
    return solve_milp(inst, G, time_limit=TIME_LIMIT, threads=THREADS, grb_params={"Seed": GRB_SEED}, **kw)


def main():
    rows = []
    for seed, inst, meta in instances():
        G = meta["G"]
        base = dict(seed=seed, n=meta["n"], G=G, rho_actual=meta["rho"], users=meta["users"])
        for rule, S in run_all_bf(inst, G).items():
            rows.append({**base, "method": rule, "lambda": None, "status": None, "runtime_s": None,
                         **evaluate(inst, G, S)})
        for lam in LAMBDAS:
            res = _solve(inst, G, lam=lam)
            rows.append({**base, "method": "MILP", "lambda": lam,
                         "status": STATUS.get(res["status"], str(res["status"])),
                         "runtime_s": round(res["runtime"], 2), **evaluate(inst, G, res["S"])})
            print(f"seed {seed} lam {lam}: {rows[-1]['status']} {rows[-1]['runtime_s']}s "
                  f"avg_flow {rows[-1]['avg_flow']:.2f} worst user {rows[-1]['max_user_wait']:.2f}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "fairness_lambda_seeds.csv", index=False, float_format="%.6g")
    return out


def cap_main():
    rows = []
    for seed, inst, meta in instances():
        G = meta["G"]
        for rule, S in run_all_bf(inst, G).items():
            h = evaluate(inst, G, S)
            res = _solve(inst, G, cap=h["max_user_wait"])
            m = evaluate(inst, G, res["S"])
            rows.append(dict(seed=seed, n=meta["n"], G=G, rho_actual=meta["rho"], rule=rule,
                             cap=h["max_user_wait"], rule_avg_flow=h["avg_flow"],
                             milp_avg_flow=m["avg_flow"], milp_max_user_wait=m["max_user_wait"],
                             flow_reduction_pct=(1 - m["avg_flow"] / h["avg_flow"]) * 100,
                             status=STATUS.get(res["status"], str(res["status"])),
                             runtime_s=round(res["runtime"], 2)))
            r = rows[-1]
            print(f"seed {seed} {rule:7s} cap {r['cap']:.2f}: {r['status']} {r['runtime_s']}s "
                  f"flow {r['rule_avg_flow']:.2f} -> {r['milp_avg_flow']:.2f} ({r['flow_reduction_pct']:.1f}%)",
                  flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "fairness_cap_seeds.csv", index=False, float_format="%.6g")
    summary = out.groupby("rule", sort=False)[["cap", "rule_avg_flow", "milp_avg_flow", "milp_max_user_wait",
                                               "flow_reduction_pct"]].mean()
    print("\nMean over the five samples (slots; reduction in %):")
    print(summary.round(2).to_string())
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="sweep", choices=["sweep", "cap"])
    {"sweep": main, "cap": cap_main}[ap.parse_args().cmd]()
