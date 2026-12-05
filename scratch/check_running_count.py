"""Check how solve_milp handles running_count in the rolling-horizon scheduler (src/adaptive.py).

Read-only with respect to src/ and data/: nothing there is edited or written. Everything is done by
monkeypatching module attributes at run time. The only output is scratch/running_count_check.csv.

For every dispatch that reaches the MILP while replaying adaptive_schedule() on each
data/instances/P100_*.csv, the local problem is solved twice:
  (i)  as the current code does: start window r_j .. min(r_j + W^max, H - p_j), W^max from _best_heuristic;
  (ii) W^max disabled: every waiting job may start in 0 .. H - p_j, H = max_j r_j + sum_j p_j
       (the safe horizon). Running rows stay fixed at slot 0 in both.
It counts dispatches whose objectives differ and dispatches whose set of "start now" jobs differs.
It then replays the whole schedule with (ii) and scores both replays with src.metrics.evaluate.

Backends
  gurobi  (default when gurobipy imports): (i) is src.milp.solve_milp itself; (ii) is the same function
          with src.milp._best_heuristic patched to return None, which makes the code use wmax = H.
  highs   (fallback, scipy.optimize.milp): the same model (lam = 0, no cap, so Z is irrelevant). The
          start windows come from the real src.milp._best_heuristic and lines 78-94 of src/milp.py.
          A stub gurobipy module is installed only so that src.adaptive / src.milp can be imported.
          Caveat: with tied optima, HiGHS may return a different optimal start set than Gurobi, so
          the "current" replay can differ slightly from data/results/adaptive.csv without any bug.

Run from the repository root:  python -B scratch/check_running_count.py [--backend gurobi|highs]
"""
import argparse
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

ap = argparse.ArgumentParser()
ap.add_argument("--backend", choices=["gurobi", "highs"], default=None)
ap.add_argument("--only", default=None, help="substring filter on instance names")
args = ap.parse_args()

try:
    import gurobipy  # noqa: F401
    HAVE_GUROBI = True
except ImportError:
    HAVE_GUROBI = False
BACKEND = args.backend or ("gurobi" if HAVE_GUROBI else "highs")
if BACKEND == "gurobi" and not HAVE_GUROBI:
    sys.exit("gurobipy is not installed; use --backend highs")

if not HAVE_GUROBI:  # stub so `import gurobipy` / `from gurobipy import GRB` in src/ succeed
    stub = types.ModuleType("gurobipy")
    stub.GRB = types.SimpleNamespace(OPTIMAL=2, INFEASIBLE=3, BINARY="B", MINIMIZE=1)
    sys.modules["gurobipy"] = stub

import src.adaptive as adaptive  # noqa: E402
import src.milp as milp  # noqa: E402
from src.heuristics import run_rule  # noqa: E402
from src.make_instance import INST_DIR, load_instance  # noqa: E402
from src.metrics import evaluate  # noqa: E402

OPTIMAL = 2
ORIGINAL_SOLVE = adaptive.solve_milp          # == milp.solve_milp
ORIGINAL_DISPATCH = adaptive._dispatch


# ---------------------------------------------------------------- solvers
def _gurobi_solve(local, G, running_count, use_wmax, **kw):
    if use_wmax:
        return ORIGINAL_SOLVE(local, G, running_count=running_count, **kw)
    saved = milp._best_heuristic
    milp._best_heuristic = lambda *a, **k: None   # -> wmax = r.max() + p.sum() = H, no warm start
    try:
        return ORIGINAL_SOLVE(local, G, running_count=running_count, **kw)
    finally:
        milp._best_heuristic = saved


def _highs_solve(local, G, running_count, use_wmax, **kw):
    import scipy.sparse as sp
    from scipy.optimize import Bounds, LinearConstraint, milp as scipy_milp

    r, p, g = (local[c].to_numpy().astype(int) for c in ("r", "p", "g"))
    n = len(local)
    heur = milp._best_heuristic(local, G, 0.0, None, running_count) if use_wmax else None
    wmax = int(np.floor(heur[2] - p.sum() + 1e-9)) if heur is not None else int(r.max() + p.sum())
    H = int(r.max() + p.sum())
    last = np.minimum(r + wmax, H - p)
    last[:running_count] = 0
    idx = [(j, t) for j in range(n) for t in range(r[j], last[j] + 1)]
    nv = len(idx)

    rows, cols, vals = [], [], []
    for v, (j, s) in enumerate(idx):                      # start_once
        rows.append(j); cols.append(v); vals.append(1.0)
    lo, hi = [1.0] * n, [1.0] * n
    cap_rows, cap_cols, cap_vals = [], [], []
    for v, (j, s) in enumerate(idx):                      # capacity
        for t in range(s, s + p[j]):
            cap_rows.append(t); cap_cols.append(v); cap_vals.append(float(g[j]))
    C = sp.csr_matrix((cap_vals, (cap_rows, cap_cols)), shape=(H, nv))
    keep = np.asarray(C.sum(axis=1)).ravel() > G          # same skip rule as milp.py:106
    A = sp.vstack([sp.csr_matrix((vals, (rows, cols)), shape=(n, nv)), C[keep]])
    lo += [-np.inf] * int(keep.sum()); hi += [float(G)] * int(keep.sum())
    c = np.array([t + p[j] - r[j] for j, t in idx], dtype=float)

    res = scipy_milp(c, constraints=LinearConstraint(A, lo, hi), integrality=np.ones(nv),
                     bounds=Bounds(np.zeros(nv), np.ones(nv)),
                     options=dict(time_limit=kw.get("time_limit", 300), mip_rel_gap=0.0))
    if res.status != 0:
        return dict(status=res.status, S=None, objective=None, wmax=wmax, n_vars=nv + 1)
    S = np.full(n, -1)
    for v, (j, t) in enumerate(idx):
        if res.x[v] > 0.5:
            S[j] = t
    return dict(status=OPTIMAL, S=S, objective=float(res.fun), wmax=wmax, n_vars=nv + 1)


SOLVE = _gurobi_solve if BACKEND == "gurobi" else _highs_solve
_cache = {}


def solve_cached(local, G, running_count, use_wmax, **kw):
    key = (use_wmax, running_count, G, local[["r", "p", "g"]].to_numpy().tobytes())
    if key not in _cache:
        _cache[key] = SOLVE(local, G, running_count, use_wmax, **kw)
    return _cache[key]


# ---------------------------------------------------------------- replays
def replay(inst, G, mode):
    """mode 'current': return (i) to the scheduler, also solving (ii) for comparison.
       mode 'no_wmax': return (ii) to the scheduler."""
    stats = dict(dispatch_calls=0, milp_solves=0, obj_differ=0, start_now_differ=0, max_obj_diff=0.0)

    def counting_dispatch(*a, **k):
        stats["dispatch_calls"] += 1
        return ORIGINAL_DISPATCH(*a, **k)

    def patched_solve(local, G_, running_count=0, **kw):
        stats["milp_solves"] += 1
        if mode == "no_wmax":
            return solve_cached(local, G_, running_count, False, **kw)
        a = solve_cached(local, G_, running_count, True, **kw)
        b = solve_cached(local, G_, running_count, False, **kw)
        if a["status"] != OPTIMAL or b["status"] != OPTIMAL:
            raise RuntimeError(f"non-optimal local solve: {a['status']}, {b['status']}")
        diff = abs(a["objective"] - b["objective"])
        stats["max_obj_diff"] = max(stats["max_obj_diff"], diff)
        stats["obj_differ"] += diff > 1e-6
        now_a = set(np.where(a["S"][running_count:] == 0)[0])
        now_b = set(np.where(b["S"][running_count:] == 0)[0])
        stats["start_now_differ"] += now_a != now_b
        return a

    adaptive._dispatch, adaptive.solve_milp = counting_dispatch, patched_solve
    try:
        S = adaptive.adaptive_schedule(inst, G)
    finally:
        adaptive._dispatch, adaptive.solve_milp = ORIGINAL_DISPATCH, ORIGINAL_SOLVE
    return S, stats


def main():
    res_dir = ROOT / "data" / "results"
    offline = pd.read_csv(res_dir / "milp.csv").set_index("instance")
    saved = pd.read_csv(res_dir / "adaptive.csv").set_index("instance")
    rows = []
    for path in sorted(INST_DIR.glob("P100_*.csv")):
        if args.only and args.only not in path.stem:
            continue
        t0 = time.time()
        inst, meta = load_instance(path)
        G = meta["G"]
        S_cur, st = replay(inst, G, "current")
        S_fix, st_fix = replay(inst, G, "no_wmax")
        rows.append({
            "instance": path.stem,
            "dispatch_calls": st["dispatch_calls"],
            "milp_solves": st["milp_solves"],
            "dispatches_obj_differ": st["obj_differ"],
            "dispatches_start_now_differ": st["start_now_differ"],
            "adaptive_avg_flow_current": evaluate(inst, G, S_cur)["avg_flow"],
            "adaptive_avg_flow_no_wmax": evaluate(inst, G, S_fix)["avg_flow"],
            "sjf_avg_flow": evaluate(inst, G, run_rule(inst, G, "SJF"))["avg_flow"],
            "offline_milp_avg_flow": offline.loc[path.stem, "avg_flow"],
            "adaptive_csv_avg_flow": saved.loc[path.stem, "adaptive_avg_flow"],
            "max_obj_diff": st["max_obj_diff"],
            "backend": BACKEND,
        })
        print(f"{path.stem}: {rows[-1]}  ({time.time() - t0:.0f}s)", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "scratch" / "running_count_check.csv", index=False, float_format="%.6f")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
