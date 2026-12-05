"""Adaptive scheduler with deterministic tie-breaking. Run from the repository root:
python -m src.compare_adaptive_tiebreak

For each of the 12 saved instances (data/instances/P100_*.csv):
  - run adaptive_schedule(..., tiebreak=True) twice, each queue solve with threads=1: once with Gurobi's
    default Seed (0) and once with Seed = ALT_SEED, and check that the two schedules are identical;
  - for comparison, run the original scheduler (tiebreak=False) under the same two seeds and record
    whether its schedule changes with the seed.
Writes data/results/adaptive_tiebreak.csv: the columns of adaptive.csv without fraction_of_sjf_gap_closed,
plus adaptive_vs_sjf_pct = (adaptive avg_flow / SJF avg_flow - 1) * 100 (negative = adaptive better).
Writes data/results/adaptive_tiebreak_check.csv: per instance, whether each variant's schedule is identical
under the two seeds, its avg flow under each, and the mean tie-broken run time.
"""
import time

import numpy as np
import pandas as pd

from src.adaptive import adaptive_schedule
from src.heuristics import run_rule
from src.make_instance import INST_DIR, ROOT, load_instance
from src.metrics import evaluate

ALT_SEED = 12345


def compare():
    results = ROOT / "data" / "results"
    offline = pd.read_csv(results / "milp.csv").set_index("instance")
    rows, checks = [], []
    for path in sorted(INST_DIR.glob("P100_*.csv")):
        inst, meta = load_instance(path)
        G = meta["G"]
        ref = offline.loc[path.stem]
        if ref.status != "optimal" or ref.G != G or ref.n != len(inst):
            raise ValueError(f"missing matching offline optimum for {path.stem}")
        t = time.time()
        tb0 = adaptive_schedule(inst, G, tiebreak=True)
        tb1 = adaptive_schedule(inst, G, tiebreak=True, grb_params={"Seed": ALT_SEED})
        tb_time = time.time() - t
        if not np.array_equal(tb0, tb1):
            raise AssertionError(f"tie-broken schedule depends on the Gurobi seed for {path.stem}")
        old0 = adaptive_schedule(inst, G)
        old1 = adaptive_schedule(inst, G, grb_params={"Seed": ALT_SEED})

        sjf = evaluate(inst, G, run_rule(inst, G, "SJF"))
        online = evaluate(inst, G, tb0)
        if online["total_flow"] < ref.total_flow:
            raise ValueError(f"online schedule beats the saved offline optimum for {path.stem}")
        rows.append(dict(instance=path.stem, G=G, delta_min=meta["delta_min"],
                         sjf_avg_flow=sjf["avg_flow"], offline_avg_flow=ref.avg_flow,
                         adaptive_avg_flow=online["avg_flow"], adaptive_avg_wait=online["avg_wait"],
                         adaptive_max_user_wait=online["max_user_wait"],
                         adaptive_vs_sjf_pct=(online["avg_flow"] / sjf["avg_flow"] - 1) * 100))
        e0, e1 = evaluate(inst, G, old0), evaluate(inst, G, old1)
        checks.append(dict(instance=path.stem, tiebreak_identical=True,
                           tiebreak_avg_flow=online["avg_flow"],
                           untied_identical=bool(np.array_equal(old0, old1)),
                           untied_avg_flow_seed0=e0["avg_flow"], untied_avg_flow_seedalt=e1["avg_flow"],
                           tiebreak_runtime_s=round(tb_time / 2, 1)))
        print(checks[-1], flush=True)
    return pd.DataFrame(rows), pd.DataFrame(checks)


if __name__ == "__main__":
    table, checks = compare()
    table.to_csv(ROOT / "data/results/adaptive_tiebreak.csv", index=False, float_format="%.6f")
    checks.to_csv(ROOT / "data/results/adaptive_tiebreak_check.csv", index=False, float_format="%.6f")
    print(table.to_string(index=False))
    print(checks.to_string(index=False))
    d = table.adaptive_avg_flow.round(6) - table.sjf_avg_flow.round(6)
    print(f"adaptive vs SJF: worse {(d > 0).sum()}, equal {(d == 0).sum()}, better {(d < 0).sum()}")
