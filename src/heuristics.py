"""Benchmark list-scheduling rules: FCFS, SJF, EDF (interim report, Appendix D).

Time runs in slots. At each slot t:
  - jobs that completed by t release their GPUs (a job started at s occupies slots s .. s+p-1);
  - the queue Q_t = {released, not yet started jobs} is sorted by a priority key;
  - FCFS (key r): start jobs in order, stop at the first that does not fit (no overtaking);
  - SJF  (key p) and EDF (key d): scan the whole sorted queue, start every job that fits.
Ties are broken by release time, then job index. Jobs are non-preemptive.

Every rule is myopic: it never leaves a job waiting if that job fits (FCFS excepted, where a
blocked head of the queue holds everyone behind it). The MILP can wait on purpose.
"""
import numpy as np

RULES = {
    "FCFS": dict(key="r", strict=True),
    "SJF": dict(key="p", strict=False),
    "EDF": dict(key="d", strict=False),
}


def list_schedule(inst, G, key, strict):
    """Simulate one list-scheduling rule. Returns start slots S (numpy array, one per row of inst)."""
    r = inst["r"].to_numpy()
    p = inst["p"].to_numpy()
    g = inst["g"].to_numpy()
    prio = inst[key].to_numpy()
    n = len(inst)
    if g.max() > G:
        raise ValueError(f"a job needs {g.max()} GPUs but the cluster has only G={G}")

    order = sorted(range(n), key=lambda j: (prio[j], r[j], j))   # fixed priority order
    S = np.full(n, -1)
    running = []        # (end_slot, gpus) of started jobs
    free = G
    t = 0
    while (S < 0).any():
        # release GPUs of jobs finished by slot t
        still = []
        for end, gpus in running:
            if end <= t:
                free += gpus
            else:
                still.append((end, gpus))
        running = still

        for j in order:
            if S[j] >= 0 or r[j] > t:
                continue
            if g[j] <= free:
                S[j] = t
                free -= g[j]
                running.append((t + p[j], g[j]))
            elif strict:
                break       # FCFS: the head of the queue blocks everyone behind it

        # nothing changes until the next release or completion: jump there
        future = [end for end, _ in running if end > t] + [r[j] for j in range(n) if S[j] < 0 and r[j] > t]
        if (S < 0).any():
            t = min(future) if future else t + 1
    return S


def run_rule(inst, G, rule):
    """Start slots for rule in {"FCFS", "SJF", "EDF"}."""
    return list_schedule(inst, G, **RULES[rule])


def run_all(inst, G):
    """Dict rule -> start slots, for every benchmark rule."""
    return {rule: run_rule(inst, G, rule) for rule in RULES}
