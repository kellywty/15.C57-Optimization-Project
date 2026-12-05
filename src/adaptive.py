"""Event-driven MILP dispatch with unknown future arrivals and known runtimes."""
import numpy as np
import pandas as pd
from gurobipy import GRB

from src.milp import solve_milp


def _dispatch(queue, running, now, G):
    """Choose starts now using only released jobs and current GPU commitments."""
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
    result = solve_milp(local, G, running_count=len(fixed), threads=1, mip_gap=0)
    if result["status"] != GRB.OPTIMAL:
        raise RuntimeError(f"queue MILP at slot {now} ended with status {result['status']}")
    return queue.index[result["S"][len(fixed):] == 0]


def adaptive_schedule(inst, G):
    """Replay arrivals, returning start slots in input row order (base flow objective)."""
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
            dispatch = _dispatch(queue, running, now, G)
            starts[dispatch] = now
            running.extend((now + job.p, job.g) for job in queue.loc[dispatch].itertuples())
            queue = queue.drop(dispatch)
    return starts
