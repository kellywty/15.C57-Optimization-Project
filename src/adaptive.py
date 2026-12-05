"""Event-driven MILP dispatch with unknown future arrivals and known runtimes."""
import numpy as np
import pandas as pd
from gurobipy import GRB

from src.milp import solve_milp


def _dispatch(queue, running, now, G, tiebreak=False, grb_params=None):
    """Choose starts now using only released jobs and current GPU commitments.

    tiebreak    add solve_milp's secondary term eps * sum_j w_j * t * x_jt over the waiting jobs, so that
                among plans with the same total flow the solver returns one canonical plan. The weights
                are distinct ranks: sorting the queue by (p, queue position), the shortest job gets
                weight m (queue length) and the longest 1. Short jobs are thus preferred early, and
                identical jobs (same p and g) are ordered first come, first served. (Weights w = p would
                start long jobs first, and could not separate identical jobs.)
    grb_params  extra Gurobi parameters for each queue solve (e.g. {"Seed": 1}).
    """
    free = G - sum(width for _, width in running)
    if queue.g.sum() <= free:
        return queue.index                 # all can start now, minimizing every start time
    if queue.g.min() > free:
        return queue.index[:0]

    # Express the problem in slots relative to now. Elapsed wait and processing
    # times are constants in total flow, so minimizing future waiting is equivalent.
    # Fixed rows occupy their original GPUs for exactly their remaining durations.
    fixed = pd.DataFrame([
        dict(r=0, p=end - now, g=width, user="", d=end - now)
        for end, width in running
    ])
    waiting = queue.assign(r=0, d=queue.d - now, user="")  # base objective has no user penalty
    local = pd.concat([fixed, waiting], ignore_index=True)
    extra = {}
    if tiebreak:
        m = len(waiting)
        rank = np.empty(m)
        rank[np.lexsort((np.arange(m), waiting.p.to_numpy()))] = np.arange(m, 0, -1)
        extra = dict(tiebreak_eps="auto", tiebreak_weights=np.concatenate([np.zeros(len(fixed)), rank]))
    if grb_params:
        extra["grb_params"] = grb_params
    result = solve_milp(local, G, running_count=len(fixed), threads=1, mip_gap=0, **extra)
    if result["status"] != GRB.OPTIMAL:
        raise RuntimeError(f"queue MILP at slot {now} ended with status {result['status']}")
    return queue.index[result["S"][len(fixed):] == 0]


def adaptive_schedule(inst, G, tiebreak=False, grb_params=None):
    """Replay arrivals, returning start slots in input row order (base flow objective).

    tiebreak=True breaks ties between equally optimal queue plans deterministically (see _dispatch);
    the default False reproduces the original behaviour.
    """
    starts = np.full(len(inst), -1, dtype=int)
    # Only the replay driver sees the arrival stream. Each dispatch receives
    # the waiting queue and running commitments, with stable ties by input row.
    jobs = inst[["r", "p", "g", "user", "d"]].reset_index(drop=True)
    arrivals = iter(jobs.groupby("r", sort=True))
    arrival = next(arrivals, None)
    queue = jobs.iloc[:0]
    running = []                         # (absolute end slot, GPU width)
    while arrival is not None or not queue.empty:
        events = [end for end, _ in running]
        if arrival is not None:
            events.append(arrival[0])
        now = min(events)
        running = [(end, width) for end, width in running if end > now]
        if arrival is not None and arrival[0] == now:
            batch = arrival[1]
            if (batch.g > G).any() or (batch.g <= 0).any() or (batch.p <= 0).any():
                raise ValueError("each arrival needs positive duration and GPU demand within capacity")
            queue = pd.concat([queue, batch])
            arrival = next(arrivals, None)
        if not queue.empty:
            dispatch = _dispatch(queue, running, now, G, tiebreak, grb_params)
            starts[dispatch] = now
            running.extend((now + job.p, job.g) for job in queue.loc[dispatch].itertuples())
            queue = queue.drop(dispatch)
    return starts
