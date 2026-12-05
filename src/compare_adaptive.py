"""Run from the repository root with python -m src.compare_adaptive."""
import pandas as pd

from src.adaptive import adaptive_schedule
from src.heuristics import run_rule
from src.make_instance import INST_DIR, ROOT, load_instance
from src.metrics import evaluate


def compare():
    results = ROOT / "data" / "results"
    offline = pd.read_csv(results / "milp.csv").set_index("instance")
    rows = []
    for path in sorted(INST_DIR.glob("P100_*.csv")):
        inst, meta = load_instance(path)
        G = meta["G"]
        ref = offline.loc[path.stem]
        if ref.status != "optimal" or ref.G != G or ref.n != len(inst):
            raise ValueError(f"missing matching offline optimum for {path.stem}")
        sjf = evaluate(inst, G, run_rule(inst, G, "SJF"))
        online = evaluate(inst, G, adaptive_schedule(inst, G))
        if online["total_flow"] < ref.total_flow:
            raise ValueError(f"online schedule beats the saved offline optimum for {path.stem}")
        room = sjf["total_flow"] - ref.total_flow
        saved = sjf["total_flow"] - online["total_flow"]
        rows.append(dict(instance=path.stem, G=G, delta_min=meta["delta_min"],
                         sjf_avg_flow=sjf["avg_flow"], offline_avg_flow=ref.avg_flow,
                         adaptive_avg_flow=online["avg_flow"], adaptive_avg_wait=online["avg_wait"],
                         adaptive_max_user_wait=online["max_user_wait"],
                         fraction_of_sjf_gap_closed=saved / room if room else None))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    table = compare()
    table.to_csv(ROOT / "data/results/adaptive.csv", index=False, float_format="%.6f")
    print(table.to_string(index=False))
