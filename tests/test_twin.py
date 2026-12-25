"""Checks of the digital twin and the exported artifacts.  Run: python tests/test_twin.py"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import data, lab  # noqa: E402
from src.twin import QMAX, S, SLA, FIXED, SP, dp_alloc, gen_slice, make_episode, gen_window, queue_sim, sweep_slice  # noqa: E402


def fresh():
    return [np.zeros(QMAX), np.zeros(QMAX), np.zeros(QMAX), np.zeros(QMAX), np.zeros(QMAX), np.zeros(2, np.int64)]


def test_determinism_and_conservation():
    g1, g2 = gen_slice(SP[0], 3, 20.0, 0.0, 0, 1.0, 5), gen_slice(SP[0], 3, 20.0, 0.0, 0, 1.0, 5)
    assert np.array_equal(g1[0], g2[0]) and np.array_equal(g1[3], g2[3])
    g = gen_slice(SP[2], 20, 14.0, 0.0, 0, 1.0, 9)
    o = queue_sim(g[0], g[1], g[2], g[3], 0.3, SLA[2], FIXED[2], *fresh())
    assert o[5] == 0 and abs(o[4] * 1e6 + o[6] - g[0].sum()) < 1e-3 * g[0].sum()


def test_more_share_never_hurts():
    A = np.arange(1, 47) / 50.0
    ep = make_episode(7, 60)
    for s in range(S):
        g = gen_window(ep, 20, s, 1.0)
        r = sweep_slice(g[0], g[1], g[2], g[3], A, SLA[s], FIXED[s], *fresh())
        assert (np.diff(r[:, 3]) <= 1e-9).all()


def test_allocator_is_exact():
    c = np.random.default_rng(0).random((1, 3, 6))
    u = dp_alloc(c, 8)[0]
    best = min(((c[0, 0, i - 1] + c[0, 1, j - 1] + c[0, 2, 8 - i - j - 1], (i, j, 8 - i - j)) for i in range(1, 7) for j in range(1, 7) if 1 <= 8 - i - j <= 6), key=lambda x: x[0])
    assert tuple(u) == best[1]


def test_traces_are_valid_allocations():
    for n in data.ALL_ALLOCATORS:
        u, v, p, b = data.alloc_arrays(n)
        assert (u.sum(-1) == 50).all() and (u >= 1).all() and (v >= 0).all() and (v <= 1.0001).all()


def test_traces_agree_with_the_notebook_numbers():
    """The ordering and the headline penalty in results.json must match what the traces say."""
    R = data.results()
    order = sorted(["Equal split", "Strict priority", "Analytic M/G/1 + DP", "AI allocator", "Oracle"], key=lambda n: R["penalty"][n])
    assert order == ["Oracle", "AI allocator", "Analytic M/G/1 + DP", "Strict priority", "Equal split"]
    # unweighted-by-events per-second penalty keeps the same order
    m = {n: data.penalty_series(n).mean() for n in order}
    assert sorted(m, key=m.get) == order


def test_workbench_best_split_is_no_worse():
    res = lab.workbench((2, 8, 16, 18, 10), 0.0, 0.85, False, 1)
    best = lab.evaluate(res, res["best"])["penalty"]
    for u in (np.full(5, 10), lab.rule_units(res["offered"], res["mu"], 0.85), lab.units_from_weights([5, 1, 1, 1, 3])):
        assert best <= lab.evaluate(res, u)["penalty"] + 1e-6
    assert res["best"].sum() == 50 and (res["best"] >= 1).all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
