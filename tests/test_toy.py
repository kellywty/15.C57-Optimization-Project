"""Toy example from the interim report (G = 4, kappa = 2): known total flow times."""
from pathlib import Path

import pytest

from src.heuristics import run_rule
from src.make_instance import load_instance
from src.metrics import evaluate

TOY = Path(__file__).resolve().parents[1] / "data" / "instances" / "toy.csv"


@pytest.fixture
def toy():
    inst, meta = load_instance(TOY)
    return inst, meta["G"]


@pytest.mark.parametrize("rule, total_flow, starts", [
    ("FCFS", 24, [0, 2, 5, 9]),   # A, B, C, D
    ("SJF", 21, [0, 7, 1, 5]),
    ("EDF", 22, [0, 5, 1, 8]),
])
def test_heuristics_match_report(toy, rule, total_flow, starts):
    inst, G = toy
    S = run_rule(inst, G, rule)
    assert S.tolist() == starts
    assert evaluate(inst, G, S)["total_flow"] == total_flow


def test_milp_optimum(toy):
    from src.milp import solve_milp
    inst, G = toy
    res = solve_milp(inst, G)
    assert res["objective"] == pytest.approx(19)
    assert res["gap"] == pytest.approx(0)
    assert evaluate(inst, G, res["S"])["total_flow"] == 19


def test_fairness_penalty_lowers_worst_user_wait(toy):
    from src.milp import solve_milp
    inst, G = toy
    base = evaluate(inst, G, solve_milp(inst, G)["S"])
    fair = evaluate(inst, G, solve_milp(inst, G, lam=3)["S"])
    assert fair["max_user_wait"] < base["max_user_wait"]
    assert fair["total_flow"] >= base["total_flow"]
