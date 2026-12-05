import pandas as pd
import pytest

from src.adaptive import adaptive_schedule
from src.metrics import evaluate


def instance(rows):
    jobs = pd.DataFrame(rows, columns=["r", "p", "g"])
    return jobs.assign(user=range(len(rows)), d=jobs.r + 2 * jobs.p)


def test_can_defer_the_shortest_job_to_pack_two_jobs():
    jobs = instance([(0, 3, 2), (0, 4, 1), (0, 4, 1)])
    starts = adaptive_schedule(jobs, 2)
    assert starts.tolist() == [4, 0, 0]
    assert evaluate(jobs, 2, starts)["total_flow"] == 15


def test_future_arrivals_do_not_change_earlier_dispatches():
    prefix = instance([(0, 3, 2), (0, 4, 1), (0, 4, 1)])
    # Put the future rows first to also check mapping to the caller's row order.
    stream = pd.concat([instance([(1, 1, 2)] * 8), prefix])
    before = adaptive_schedule(prefix, 2)
    after = adaptive_schedule(stream, 2)[-len(prefix):]
    assert (before < 1).tolist() == (after < 1).tolist()
    assert (after[:1] >= 4).all()


def test_running_jobs_hold_capacity_until_completion():
    jobs = instance([(0, 6, 2), (1, 2, 2), (1, 1, 1), (1, 1, 1), (6, 1, 1)])
    starts = adaptive_schedule(jobs, 3)
    assert starts[0] == 0 and starts[1] == starts[4] == 6
    assert sorted(starts[2:4]) == [1, 2]
    evaluate(jobs, 3, starts)


def test_empty_stream_and_oversize_arrival():
    assert adaptive_schedule(instance([]), 2).size == 0
    with pytest.raises(ValueError, match="capacity"):
        adaptive_schedule(instance([(4, 1, 3)]), 2)
