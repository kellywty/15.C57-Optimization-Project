"""Time-indexed MILP for non-preemptive GPU job scheduling (interim report, Appendix B).

Variables  x[j, t] = 1 if job j starts in slot t.
Objective  min  sum_j sum_t (t + p_j - r_j) x[j, t]  +  lam * Z          (total flow time + fairness penalty)
s.t.       sum_t x[j, t] = 1                                   for all j  (each job starts once, after release)
           sum_j sum_{s = t-p_j+1}^{t} g_j x[j, s] <= G       for all t  (GPU capacity in every slot)
           Z >= (1/|J_u|) sum_{j in J_u} sum_t (t - r_j) x[j, t]   for all u  (Z = worst user's average wait)
           Z <= cap                                            (optional cap variant)

Start-time window. Job j may start in slots r_j .. r_j + Wmax. Instead of a loose horizon, Wmax comes from
the best heuristic schedule, and this never cuts off an optimal solution: with UB = that schedule's objective,
every job's flow is at least p_j and Z >= 0, so in any schedule at least as good,
    W_j  <=  sum_k W_k  =  sum_k F_k - sum_k p_k  <=  UB - sum_k p_k  =: Wmax.
(With a cap the heuristic may violate it, so the loose bound horizon_ub is used instead.)
Starts are also capped at H - p_j with H = max_j r_j + sum_j p_j (report's safe horizon): some optimal
schedule keeps at least one job running in every slot after the last release, so it finishes by H.
"""
import time

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from src.heuristics import run_all
from src.metrics import evaluate, user_waits


_ENV = None


def _env():
    """One quiet Gurobi environment, shared by all solves (no license banner in the output)."""
    global _ENV
    if _ENV is None:
        _ENV = gp.Env(empty=True)
        _ENV.setParam("OutputFlag", 0)
        _ENV.start()
    return _ENV


def _best_heuristic(inst, G, lam, cap, running_count):
    """Best heuristic by the MILP objective, among those satisfying the cap. Returns (name, S, objective)."""
    best = None
    for rule, S in run_all(inst, G).items():
        if np.any(S[:running_count] != 0):
            continue
        m = evaluate(inst, G, S)
        if cap is not None and m["max_user_wait"] > cap + 1e-9:
            continue
        obj = m["total_flow"] + lam * m["max_user_wait"]
        if best is None or obj < best[2]:
            best = (rule, S, obj)
    return best


def tiebreak_bound(w, last, running_count=0):
    """Largest possible value of the tie-break term sum_j w_j * t * x[j, t] over the non-running rows
    (w >= 0): every such job starts exactly once, at the latest at slot last[j]."""
    w, last = np.asarray(w, dtype=float), np.asarray(last)
    return float((w[running_count:] * last[running_count:]).sum())


def solve_milp(inst, G, lam=0.0, cap=None, time_limit=300, mip_gap=1e-4, warm_start=True,
               threads=0, verbose=False, running_count=0, tiebreak_eps=None, tiebreak_weights=None, grb_params=None):
    """Solve the scheduling MILP on one instance.

    lam   fairness weight on Z (worst user's average wait, in slots). Total flow sums over all n jobs
          while Z is one average, so lam must be of order n before it changes the schedule.
    cap   optional upper bound on Z (cap variant); None = no cap.
    running_count   in a rolling subproblem, the first rows are already running. They
                    start at local slot zero and p is their known remaining duration.
    tiebreak_eps    None (default): objective as above. Otherwise adds the secondary term
                    eps * sum_{j not running} sum_t w_j * t * x[j, t], w = tiebreak_weights (default p).
                    "auto" picks eps = 1 / (B + 1), with B = tiebreak_bound(...) the largest value the
                    sum can take; a number is used as given. Either way eps * B < 1 is asserted. With
                    lam = 0 the primary objective is an integer, so the term can never change the
                    primary optimum: it only orders plans whose total flow is equal. Requires lam = 0.
                    Note: plans with equal total flow have equal sum of start times, so weights w = p
                    start LONG jobs first (rearrangement inequality); to start short jobs first give
                    short jobs the larger weights (see adaptive._dispatch).
    tiebreak_weights  optional nonnegative weight per row of inst (running rows ignored); default p.
    grb_params      optional dict of extra Gurobi parameters (e.g. {"Seed": 1}), applied last.
    Returns a dict: S (start slots, one per row of inst), status, objective, bound, gap, runtime,
    n_vars, n_constrs, warm (heuristic used for the start/bound), wmax. With a tie-break, objective
    and bound include the eps term; primary_objective (total flow + lam * Z) and tiebreak_eps are
    added.
    """
    t_build = time.time()
    r, p, g = (inst[c].to_numpy() for c in ("r", "p", "g"))
    users = inst["user"].to_numpy()
    n = len(inst)
    if g.max() > G:
        raise ValueError(f"a job needs {g.max()} GPUs but G={G}")

    if not 0 <= running_count <= n or np.any(r[:running_count] != 0) or g[:running_count].sum() > G:
        raise ValueError("running jobs must fit together at local slot zero")

    heur = _best_heuristic(inst, G, lam, cap, running_count)
    if heur is not None:
        wmax = int(np.floor(heur[2] - p.sum() + 1e-9))
    else:  # no heuristic satisfies the cap: fall back to the trivial horizon (jobs one after another)
        wmax = int(r.max() + p.sum())

    m = gp.Model("gpu_sched", env=_env())
    m.Params.OutputFlag = int(verbose)
    m.Params.TimeLimit = time_limit
    m.Params.MIPGap = mip_gap
    m.Params.Threads = threads

    # variables: x[j, t] for t in r_j .. min(r_j + wmax, H - p_j)
    H = int(r.max() + p.sum())
    last = np.minimum(r + wmax, H - p)
    last[:running_count] = 0
    idx = [(j, t) for j in range(n) for t in range(r[j], last[j] + 1)]
    x = m.addVars(idx, vtype=GRB.BINARY, name="x")

    m.addConstrs((x.sum(j, "*") == 1 for j in range(n)), name="start_once")

    # capacity: job j started at s uses g_j GPUs in slots s .. s+p_j-1
    T = H
    load = [[] for _ in range(T)]
    for (j, s) in idx:
        for t in range(s, s + p[j]):
            load[t].append((g[j], x[j, s]))
    for t, terms in enumerate(load):
        if sum(c for c, _ in terms) > G:          # skip slots that can never be over capacity
            m.addConstr(gp.LinExpr(terms) <= G, name=f"cap[{t}]")

    # fairness: Z >= average wait of every user
    Z = m.addVar(lb=0.0, name="Z")
    for u in np.unique(users):
        jobs_u = np.where(users == u)[0]
        m.addConstr(Z >= gp.quicksum((t - r[j]) * x[j, t] for j in jobs_u
                                     for t in range(r[j], last[j] + 1)) / len(jobs_u),
                    name=f"fair[{u}]")
    if cap is not None:
        m.addConstr(Z <= cap, name="cap_Z")

    primary = gp.quicksum((t + p[j] - r[j]) * x[j, t] for (j, t) in idx) + lam * Z
    eps = None
    if tiebreak_eps is None:
        m.setObjective(primary, GRB.MINIMIZE)
    else:
        if lam != 0:
            raise ValueError("tiebreak_eps needs lam = 0 (an integer primary objective)")
        w = p if tiebreak_weights is None else np.asarray(tiebreak_weights, dtype=float)
        if len(w) != n or (w[running_count:] < 0).any():
            raise ValueError("tiebreak_weights needs one nonnegative weight per row")
        bound = tiebreak_bound(w, last, running_count)
        eps = 1.0 / (bound + 1) if tiebreak_eps == "auto" else float(tiebreak_eps)
        assert eps > 0 and eps * bound < 1, f"eps={eps} too large: eps * {bound} >= 1"
        secondary = gp.quicksum(float(w[j]) * t * x[j, t] for (j, t) in idx if j >= running_count)
        m.setObjective(primary + eps * secondary, GRB.MINIMIZE)
    for name, value in (grb_params or {}).items():
        m.setParam(name, value)

    if warm_start and heur is not None:
        S0 = heur[1]
        for (j, t) in idx:
            x[j, t].Start = 1.0 if t == S0[j] else 0.0
        Z.Start = user_waits(inst, S0).max()

    build_time = time.time() - t_build
    m.optimize()

    out = dict(status=m.Status, runtime=m.Runtime, build_time=build_time, n_vars=m.NumVars,
               n_constrs=m.NumConstrs, warm=heur[0] if heur else None, wmax=wmax)
    if m.SolCount == 0:
        out.update(S=None, objective=None, bound=m.ObjBound if m.Status != GRB.INFEASIBLE else None, gap=None)
        return out
    S = np.full(n, -1)
    for (j, t), var in x.items():
        if var.X > 0.5:
            S[j] = t
    out.update(S=S, objective=m.ObjVal, bound=m.ObjBound, gap=m.MIPGap)
    if eps is not None:
        out.update(tiebreak_eps=eps, primary_objective=primary.getValue())
    return out
