"""The live workbench: build one second of traffic, run the twin for every share, find the best split."""
from __future__ import annotations

import threading

import numpy as np

from .twin import (BIG, P_MCS, P_SEMAX, QMAX, SLA, SLICES, SP, S, WEIGHTS, FIXED, dp_alloc, gen_slice, sweep_slice)

UNITS = 50
U_MAX = UNITS - (S - 1)
A_GRID = np.arange(1, U_MAX + 1) / UNITS
_LOCK = threading.Lock()          # the twin seeds numpy's global RNG, so keep runs from interleaving
KAPPA = 0.01
DEFAULT_LOAD = dict(surgery=2, vr=8, streaming=16, iot=18, v2x=10)      # sessions / players / users / thousand devices / vehicles


def se_of(s, mu):
    return float(min(SP[s, P_MCS] * 0.75 * np.log2(1 + 10 ** (mu / 10)), SP[s, P_SEMAX]))


def fresh():
    return [np.zeros(QMAX), np.zeros(QMAX), np.zeros(QMAX), np.zeros(QMAX), np.zeros(QMAX), np.zeros(2, np.int64)]


def units_from_weights(w) -> np.ndarray:
    """Largest-remainder split of 50 units with at least one unit per slice."""
    w = np.maximum(np.asarray(w, float), 1e-6)
    extra = UNITS - S
    raw = w / w.sum() * extra
    u = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - u))[: extra - u.sum()]:
        u[i] += 1
    return u + 1


def rule_units(load_mbps, mu, bw, headroom=2.5):
    """The operator rule of thumb (strict priority sized on the offered load)."""
    need = np.array([load_mbps[s] * 1e6 / (bw * 1e8 * max(se_of(s, mu[s]), 0.3)) * headroom for s in range(S)])
    u = np.ones(S, int); rem = UNITS - S
    for s in [0, 4, 1, 3]:
        give = int(max(0, min(int(np.ceil(need[s] * UNITS)) - 1, rem))); u[s] += give; rem -= give
    u[2] += rem
    return u


def workbench(load: tuple, shift_db: float, bw: float, storm: bool, seed: int) -> dict:
    """load = (surgery sessions, VR players, streaming users, IoT thousand devices, V2X vehicles)."""
    n = [load[0], load[1], load[2], load[3] * 1000.0, load[4]]
    mu = np.array([d["mu0"] for d in SLICES]) + shift_db
    v = np.zeros((S, U_MAX)); p = np.zeros((S, U_MAX)); offered = np.zeros(S)
    with _LOCK:
        for s in range(S):
            g = gen_slice(SP[s], n[s], mu[s], 0.15 if (storm and s == 3) else 0.0, 100, bw, seed * 131 + s * 17 + 5)
            r = sweep_slice(g[0], g[1], g[2], g[3], A_GRID, SLA[s], FIXED[s], *fresh())
            v[s], p[s] = r[:, 3], r[:, 2]
            offered[s] = (g[4] + g[5]) / 1e6
    cost = WEIGHTS[None, :, None] * (v + KAPPA * np.minimum(p / SLA[:, None], 5.0))[None]
    best = dp_alloc(np.ascontiguousarray(cost, dtype=np.float64), UNITS)[0]
    return dict(v=v, p=p, offered=offered, mu=mu, best=best, bw=bw)


def evaluate(res: dict, units) -> dict:
    u = np.asarray(units, int)
    vv = np.array([res["v"][s, u[s] - 1] for s in range(S)]); pp = np.array([res["p"][s, u[s] - 1] for s in range(S)])
    return dict(units=u, viol=vv, p99=pp, penalty=float((WEIGHTS * 100 * vv).sum()))
