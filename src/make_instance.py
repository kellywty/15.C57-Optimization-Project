"""Build small, discretized scheduling instances from the cleaned Alibaba GPU trace.

Input:  data/processed/jobs_clean.parquet (written by data.ipynb), times in seconds.
Output: instance tables with columns job, user, r, p, g, d (times in slots), plus a meta dict
        holding G, delta_min, kappa, rho, ...

Construction (interim report, Appendix A):
  1. keep one GPU type and jobs submitted in [t0, t0 + window);
  2. drop jobs longer than max_p_hours or wider than max_g GPUs; sample n of them;
  3. shift so min r_j = 0 and discretize: r_j <- floor(r_j / delta), p_j <- ceil(p_j / delta);
  4. add deadlines d_j = r_j + ceil(kappa * p_j);
  5. choose the cluster size G to reach a target load (plan: rho in {0.5, 0.8, 1.0, 1.2}),
     rho = sum_j g_j p_j / (G * window length in slots), so G = ceil(work / (rho * window)),
     and at least max g_j so every job fits. Alternatively pass a fixed G.
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
JOBS_PATH = ROOT / "data" / "processed" / "jobs_clean.parquet"
INST_DIR = ROOT / "data" / "instances"


def load_jobs(path=JOBS_PATH):
    """Cleaned job table, one row per job, sorted by submit time."""
    return pd.read_parquet(path)


def _candidates(jobs, gpu_type, max_p_hours, max_g):
    return jobs[(jobs.gpu_type == gpu_type) & (jobs.p_sec <= max_p_hours * 3600) & (jobs.g <= max_g)]


def busy_windows(jobs, gpu_type="P100", window_hours=4, max_p_hours=2, max_g=8):
    """Per window: jobs, distinct users, median job length (minutes) and top_user_share,
    the busiest user's share of the window's GPU work (sum of g * p). Busiest window first.

    A high top_user_share means one user's batch dominates: all the queueing is that batch,
    and the scheduling comparison becomes trivial. The index t0 is the window start in
    trace seconds; pass it to make_instance.
    """
    cand = _candidates(jobs, gpu_type, max_p_hours, max_g).assign(work=lambda d: d.g * d.p_sec)
    w = window_hours * 3600
    win = (cand.submit_time // w).astype(int)
    out = cand.groupby(win).agg(
        jobs=("job_name", "size"),
        users=("user", "nunique"),
        median_p_min=("p_sec", lambda s: round(s.median() / 60, 1)),
    )
    user_work = cand.groupby([win, "user"]).work.sum()
    out["top_user_share"] = (user_work.groupby(level=0).max() / user_work.groupby(level=0).sum()).round(2)
    out.index = out.index * w
    out.index.name = "t0"
    return out.sort_values("jobs", ascending=False)


def make_instance(jobs, t0, window_hours=4, n=50, gpu_type="P100", delta_min=5, kappa=2.0,
                  target_rho=1.0, G=None, max_p_hours=2, max_g=8, sample="random", seed=0):
    """Build one scheduling instance from real jobs submitted in [t0, t0 + window_hours).

    An instance is one self-contained scheduling problem: a set of jobs (r, p, g, user, d)
    plus a cluster size G. Every method (FCFS, SJF, EDF, MILP) is run on the same instance.

    Which jobs
        jobs         cleaned job table from load_jobs() (times in seconds).
        t0           window start, in trace seconds (an index of busy_windows()).
        window_hours length of the window jobs are taken from (default 4 h).
        gpu_type     keep only jobs that ran on this GPU type, so the pool is homogeneous.
        max_p_hours  drop jobs that run longer than this (default 2 h).
        max_g        drop jobs that need more GPUs than this (default 8).
        n            number of jobs in the instance (fewer if the window has fewer).
        sample       "random": n jobs drawn at random, arrivals spread over the window;
                     "first": the first n arrivals, a short dense burst.
        seed         random seed for sample="random"; another seed gives another instance.

    How time is measured
        delta_min    slot length Delta in minutes (default 5). All times become whole slots:
                     r = floor(seconds after first arrival / Delta), p = ceil(run seconds / Delta).
                     Smaller Delta: more precise but more MILP variables.

    Deadlines (EDF only; the trace has none)
        kappa        deadline slack: d = r + ceil(kappa * p).

    Cluster
        target_rho   congestion level (default 1.0). Load rho = sum(g * p) / (G * window slots):
                     GPU-time demanded / GPU-time available in the window. G is chosen as the
                     smallest integer >= max(g) with rho <= target_rho (G is whole, so the
                     actual rho in meta is slightly below the target). rho > 1 means more work
                     arrives than the cluster can finish within the window, so a queue builds.
        G            optional fixed number of GPUs instead (e.g. 8, 16, 32); overrides
                     target_rho. Must be >= every job's g, otherwise that job could never run.

    Returns
        inst  DataFrame, one row per job:
              job       0..n-1, in submission order
              user      anonymized user (fairness groups)
              r         release time, slots (first arrival is 0)
              p         processing time, slots (>= 1)
              g         GPUs required
              d         synthetic deadline, slots
              job_name  original trace job id
              wait_obs  Alibaba's real wait, slots (sanity check only: 6,500-GPU cluster)
        meta  dict: n, G, delta_min, kappa, gpu_type, t0, window_hours,
              rho (actual load), users (distinct users),
              horizon_ub (max r + sum p: every job surely finishes by this slot; use as MILP horizon H)
    """
    sub = _candidates(jobs, gpu_type, max_p_hours, max_g)
    sub = sub[(sub.submit_time >= t0) & (sub.submit_time < t0 + window_hours * 3600)]
    if len(sub) > n:
        sub = sub.head(n) if sample == "first" else sub.sample(n, random_state=seed).sort_values("submit_time")
    if sub.empty:
        raise ValueError("no jobs in this window")

    dt = delta_min * 60
    r = ((sub.submit_time - sub.submit_time.min()) // dt).astype(int).to_numpy()
    p = np.maximum(1, np.ceil(sub.p_sec / dt)).astype(int).to_numpy()
    g = sub.g.to_numpy()
    win_slots = int(window_hours * 60 // delta_min)   # load is measured over the whole window
    work = int((g * p).sum())
    if G is None:
        G = max(int(g.max()), math.ceil(work / (target_rho * win_slots)))
    elif G < g.max():
        raise ValueError(f"G={G} is smaller than the widest job (g={g.max()}): lower max_g or raise G")

    inst = pd.DataFrame({
        "job": range(len(sub)), "user": sub.user.to_numpy(), "r": r, "p": p, "g": g,
        "d": r + np.ceil(kappa * p).astype(int),
        "job_name": sub.job_name.to_numpy(),
        "wait_obs": np.round(sub.wait_obs_sec.to_numpy() / dt, 2),   # Alibaba's actual wait, in slots
    })
    meta = dict(n=len(inst), G=G, delta_min=delta_min, kappa=kappa, gpu_type=gpu_type,
                t0=t0, window_hours=window_hours, rho=round(work / (G * win_slots), 3),
                users=inst.user.nunique(), horizon_ub=int(r.max() + p.sum()))
    return inst, meta


def vary_demand(inst, meta, kind, target_rho, seed=0):
    """Same jobs (r, p, user) with a different GPU demand g, and G re-chosen for the same target load.

    kind  "uniform": every job needs 1 GPU;
          "trace":   the real demands (unchanged);
          "wide":    each job's g drawn at random from {1, 2, 4, 8} (synthetic, widely mixed).
    Returns (inst, meta) like make_instance.
    """
    if kind == "uniform":
        g = np.ones(len(inst), dtype=int)
    elif kind == "trace":
        g = inst["g"].to_numpy()
    elif kind == "wide":
        g = np.random.default_rng(seed).choice([1, 2, 4, 8], len(inst))
    else:
        raise ValueError(kind)
    out = inst.assign(g=g)
    win_slots = int(meta["window_hours"] * 60 // meta["delta_min"])
    work = int((g * out["p"]).sum())
    G = max(int(g.max()), math.ceil(work / (target_rho * win_slots)))
    return out, {**meta, "G": G, "rho": round(work / (G * win_slots), 3), "demand": kind}


def save_instance(inst, meta, name, folder=INST_DIR):
    """Write data/instances/<name>.csv with a '# key=value ...' first line holding meta."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.csv"
    with open(path, "w") as f:
        f.write("# " + " ".join(f"{k}={v}" for k, v in meta.items()) + "\n")
        inst.to_csv(f, index=False)
    return path


def load_instance(path):
    """Return (inst, meta). Numeric meta values (G, rho, ...) are converted back to numbers."""
    with open(path) as f:
        header = f.readline().lstrip("# ").split()
    meta = {}
    for kv in header:
        k, v = kv.split("=", 1)
        for cast in (int, float):
            try:
                v = cast(v)
                break
            except ValueError:
                pass
        meta[k] = v
    return pd.read_csv(path, comment="#"), meta
