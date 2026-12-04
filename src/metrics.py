"""Evaluation metrics for a schedule (interim report, Appendix B). All times in slots.

A schedule is just the start slot S_j of every job (same row order as the instance). From it:
  completion C_j = S_j + p_j,  wait W_j = S_j - r_j,  flow F_j = C_j - r_j.
Shared by the heuristics and the MILP, so every method is scored identically.
"""
import numpy as np
import pandas as pd


def check_schedule(inst, G, S):
    """Raise if S starts a job before its release or ever uses more than G GPUs."""
    S = np.asarray(S)
    r, p, g = (inst[c].to_numpy() for c in ("r", "p", "g"))
    if (S < r).any():
        bad = np.where(S < r)[0]
        raise ValueError(f"jobs {bad.tolist()} start before release")
    use = np.zeros(int((S + p).max()) + 1)
    for s, pj, gj in zip(S, p, g):
        use[s:s + pj] += gj
    if use.max() > G:
        raise ValueError(f"capacity exceeded: {use.max():.0f} GPUs in use at slot {int(use.argmax())} (G={G})")


def user_waits(inst, S):
    """Average wait per user, W_bar_u (Series indexed by user)."""
    W = np.asarray(S) - inst["r"].to_numpy()
    return pd.Series(W, index=inst["user"].to_numpy()).groupby(level=0).mean()


def jain_index(x):
    """Jain's fairness index (sum x)^2 / (n * sum x^2), in (0, 1]; 1 = perfectly equal.
    Defined as 1 when every value is 0 (nobody waits, so all users are treated equally)."""
    x = np.asarray(x, dtype=float)
    sq = (x ** 2).sum()
    return 1.0 if sq == 0 else x.sum() ** 2 / (len(x) * sq)


def evaluate(inst, G, S):
    """Dict of metrics for start slots S on instance inst with G GPUs."""
    S = np.asarray(S)
    check_schedule(inst, G, S)
    r, p, g, d = (inst[c].to_numpy() for c in ("r", "p", "g", "d"))
    C = S + p
    W = S - r
    F = C - r
    Wu = user_waits(inst, S)
    return {
        "total_flow": int(F.sum()),
        "avg_flow": F.mean(),
        "avg_wait": W.mean(),
        "max_wait": int(W.max()),
        "makespan": int(C.max()),
        "utilization": (g * p).sum() / (G * C.max()),
        "max_user_wait": Wu.max(),          # worst user's average wait
        "jain": jain_index(Wu.to_numpy()),
        "late_frac": (C > d).mean(),        # share of jobs missing their synthetic deadline
    }
