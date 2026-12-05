"""lambda sweep (fairness penalty) on several random samples of the main window.

Instances: T0 = 5385600, n = 50, target rho = 1.0, delta_min = 5, kappa = 2, seeds 0..4 (sample="random").
For each, solve_milp with lam in LAMBDAS (300 s limit, THREADS threads, Gurobi Seed 0), plus the heuristics.
Writes data/results/fairness_lambda_seeds.csv (one row per seed x method/lambda).
Run from the repository root: python -m src.fairness_seeds
"""
import pandas as pd

from src.backfill import run_all_bf
from src.make_instance import ROOT, load_jobs, make_instance
from src.metrics import evaluate
from src.milp import solve_milp

T0, N, RHO, SEEDS = 5385600, 50, 1.0, range(5)
LAMBDAS = [0, 1, 2, 5, 10, 20, 50, 100]
TIME_LIMIT, THREADS, GRB_SEED = 300, 4, 0


def main():
    jobs = load_jobs()
    rows = []
    for seed in SEEDS:
        inst, meta = make_instance(jobs, T0, n=N, delta_min=5, kappa=2.0, target_rho=RHO,
                                   sample="random", seed=seed)
        G = meta["G"]
        base = dict(seed=seed, n=meta["n"], G=G, rho_actual=meta["rho"], users=meta["users"])
        for rule, S in run_all_bf(inst, G).items():
            rows.append({**base, "method": rule, "lambda": None, "status": None, "runtime_s": None,
                         **evaluate(inst, G, S)})
        for lam in LAMBDAS:
            res = solve_milp(inst, G, lam=lam, time_limit=TIME_LIMIT, threads=THREADS,
                             grb_params={"Seed": GRB_SEED})
            rows.append({**base, "method": "MILP", "lambda": lam,
                         "status": {2: "optimal", 9: "time limit"}.get(res["status"], str(res["status"])),
                         "runtime_s": round(res["runtime"], 2), **evaluate(inst, G, res["S"])})
            print(f"seed {seed} lam {lam}: {rows[-1]['status']} {rows[-1]['runtime_s']}s "
                  f"avg_flow {rows[-1]['avg_flow']:.2f} worst user {rows[-1]['max_user_wait']:.2f}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "data" / "results" / "fairness_lambda_seeds.csv", index=False, float_format="%.6g")
    return out


if __name__ == "__main__":
    main()
