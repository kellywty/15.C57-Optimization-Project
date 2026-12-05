"""FCFS with (greedy) backfilling, an extra baseline. Leaves heuristics.RULES unchanged.

FCFS_BF: the queue is sorted by release time (ties by job index), as in FCFS, but the whole queue is
scanned and every job that fits is started, so a blocked head no longer holds back smaller jobs
behind it. This is list_schedule with key "r" and strict=False.

It equals EDF with kappa = 0: then d_j = r_j, so EDF's order (d, r, index) is FCFS's order
(r, r, index), and EDF also scans the whole queue. check_equals_edf_kappa0 verifies this.

Run from the repository root with python -m src.backfill: prints the toy check, checks the
EDF(kappa = 0) equivalence and writes data/results/fcfs_backfill.csv for the 12 saved instances.
"""
import numpy as np
import pandas as pd

from src.heuristics import list_schedule, run_all, run_rule
from src.make_instance import INST_DIR, ROOT, load_instance
from src.metrics import evaluate

RULE = "FCFS_BF"


def fcfs_backfill(inst, G):
    """Start slots under FCFS with greedy backfilling (one per row of inst)."""
    return list_schedule(inst, G, key="r", strict=False)


def run_all_bf(inst, G):
    """Dict rule -> start slots for FCFS, SJF, EDF (heuristics.run_all) plus FCFS_BF."""
    return {**run_all(inst, G), RULE: fcfs_backfill(inst, G)}


def check_equals_edf_kappa0(inst, G):
    """Assert FCFS_BF gives the same start slots as EDF on the instance with deadlines d = r."""
    edf0 = run_rule(inst.assign(d=inst["r"]), G, "EDF")
    bf = fcfs_backfill(inst, G)
    assert np.array_equal(bf, edf0), "FCFS_BF differs from EDF with kappa = 0"
    return bf


def main():
    results = ROOT / "data" / "results"

    toy, tmeta = load_instance(INST_DIR / "toy.csv")
    S = check_equals_edf_kappa0(toy, tmeta["G"])
    m = evaluate(toy, tmeta["G"], S)
    starts = dict(zip(toy["job"], S.tolist()))
    print(f"toy (G={tmeta['G']}): FCFS_BF starts {starts}, total flow {m['total_flow']}")
    for rule, Sr in run_all(toy, tmeta["G"]).items():
        print(f"  {rule:5s} starts {dict(zip(toy['job'], Sr.tolist()))}, "
              f"total flow {evaluate(toy, tmeta['G'], Sr)['total_flow']}")

    milp = pd.read_csv(results / "milp.csv").set_index("instance")
    rows = []
    for path in sorted(INST_DIR.glob("P100_*.csv")):
        inst, meta = load_instance(path)
        G = meta["G"]
        check_equals_edf_kappa0(inst, G)
        ref = milp.loc[path.stem]
        if ref.G != G or ref.n != len(inst):
            raise ValueError(f"milp.csv does not match {path.stem}")
        row = dict(instance=path.stem, n=meta["n"], rho_target=float(path.stem.split("rho")[1]), G=G)
        for rule, Sr in run_all_bf(inst, G).items():
            mr = evaluate(inst, G, Sr)
            row.update({f"{rule}_{k}": mr[k] for k in ("avg_flow", "max_user_wait", "jain")})
        row.update(MILP_status=ref.status, MILP_avg_flow=ref.avg_flow,
                   MILP_max_user_wait=ref.max_user_wait, MILP_jain=ref.jain)
        best3 = min(row[f"{r}_avg_flow"] for r in ("FCFS", "SJF", "EDF"))
        row["FCFS_BF_vs_FCFS_pct"] = (1 - row["FCFS_BF_avg_flow"] / row["FCFS_avg_flow"]) * 100
        row["MILP_gain_vs_FCFS_pct"] = (1 - ref.avg_flow / row["FCFS_avg_flow"]) * 100
        row["MILP_gain_vs_FCFS_BF_pct"] = (1 - ref.avg_flow / row["FCFS_BF_avg_flow"]) * 100
        row["MILP_gain_vs_best_heur_pct"] = (1 - ref.avg_flow / best3) * 100
        rows.append(row)
    out = pd.DataFrame(rows).sort_values(["n", "rho_target"], ignore_index=True)
    out.to_csv(results / "fcfs_backfill.csv", index=False, float_format="%.6f")
    print("FCFS_BF equals EDF with kappa = 0 on the toy and all 12 instances.")
    cols = ["instance", "G", "FCFS_avg_flow", "FCFS_BF_avg_flow", "SJF_avg_flow", "EDF_avg_flow",
            "MILP_avg_flow", "MILP_gain_vs_FCFS_BF_pct", "MILP_gain_vs_best_heur_pct"]
    print(out[cols].round(2).to_string(index=False))
    return out


if __name__ == "__main__":
    main()
