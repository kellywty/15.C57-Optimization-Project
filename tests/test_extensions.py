"""Tests for the extensions: FCFS with backfilling and the MILP / adaptive tie-break."""
import numpy as np
import pandas as pd
import pytest

from src.adaptive import adaptive_schedule
from src.backfill import check_equals_edf_kappa0, fcfs_backfill
from src.make_instance import INST_DIR, load_instance
from src.metrics import evaluate
from src.milp import solve_milp


def test_backfill_on_toy_equals_edf_kappa0():
    toy, meta = load_instance(INST_DIR / "toy.csv")
    S = check_equals_edf_kappa0(toy, meta["G"])
    assert S.tolist() == [0, 5, 1, 8]
    assert evaluate(toy, meta["G"], S)["total_flow"] == 22


def test_backfill_lets_small_job_pass_blocked_head():
    jobs = pd.DataFrame(dict(r=[0, 0, 0], p=[3, 2, 1], g=[2, 2, 1], user=list("abc"), d=[6, 4, 2]))
    assert fcfs_backfill(jobs, 3).tolist() == [0, 3, 0]


def test_tiebreak_keeps_primary_optimum():
    toy, meta = load_instance(INST_DIR / "toy.csv")
    base = solve_milp(toy, meta["G"])
    tied = solve_milp(toy, meta["G"], tiebreak_eps="auto")
    assert evaluate(toy, meta["G"], tied["S"])["total_flow"] == base["objective"] == 19
    assert tied["primary_objective"] == pytest.approx(19)


def test_tiebreak_rejects_large_eps_and_lambda():
    toy, meta = load_instance(INST_DIR / "toy.csv")
    with pytest.raises(AssertionError):
        solve_milp(toy, meta["G"], tiebreak_eps=1.0)
    with pytest.raises(ValueError):
        solve_milp(toy, meta["G"], lam=1, tiebreak_eps="auto")


def test_adaptive_tiebreak_is_seed_independent_with_identical_jobs():
    # identical jobs from different users: only the tie-break can separate them
    jobs = pd.DataFrame(dict(r=[0] * 6, p=[4, 4, 4, 1, 1, 2], g=[1, 1, 1, 1, 1, 2],
                             user=list("abcdef"), d=[8] * 6))
    a = adaptive_schedule(jobs, 2, tiebreak=True)
    b = adaptive_schedule(jobs, 2, tiebreak=True, grb_params={"Seed": 7})
    assert np.array_equal(a, b)
    evaluate(jobs, 2, a)
