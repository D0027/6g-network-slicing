"""Artifact loading. Pure numpy / pandas, no Streamlit."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .palette import ALLOCATORS

ART = Path(__file__).resolve().parents[1] / "artifacts"
# keys used inside traces_test.npz (same sanitiser as the notebook)
def trace_key(name: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in name).strip("_")

ALL_ALLOCATORS = ["Equal split", "Best static split", "Strict priority", "Analytic M/G/1 + DP", "Learned latency, last load", "AI allocator", "Oracle", "Analytic + forecast"]
SHORT = {k: v[0] for k, v in ALLOCATORS.items()}
SHORT["Analytic + forecast"] = "Analytic + forecast"


@lru_cache(maxsize=1)
def results() -> dict:
    return json.loads((ART / "results.json").read_text())


@lru_cache(maxsize=1)
def slices() -> list:
    return json.loads((ART / "slices.json").read_text())


@lru_cache(maxsize=1)
def _traces():
    return np.load(ART / "traces_test.npz")


def traces() -> dict:
    z = _traces()
    return {k: z[k] for k in z.files}


@lru_cache(maxsize=1)
def trace_data():
    z = _traces()
    return {k: z[k] for k in z.files}


def table(name: str) -> pd.DataFrame:
    return pd.read_csv(ART / name)


def allocator_results() -> pd.DataFrame:
    return table("allocator_results.csv").set_index("allocator")


def slice_names():
    return [d["name"] for d in slices()]


def slice_short():
    return [d["short"] for d in slices()]


def weights():
    return np.array(results()["weights"])


def sla():
    return np.array(results()["sla_ms"])


def n_scenarios() -> int:
    return int(trace_data()["units"].shape[0]) if "units" in trace_data() and trace_data()["units"].ndim else trace_data()["obs"].shape[0]


def scenario_len() -> int:
    return int(trace_data()["obs"].shape[2])


def alloc_arrays(name: str):
    """units [E,W,S], viol [E,W,S], p99 [E,W,S], backlog_mbit [E,W,S] for one allocator."""
    k = trace_key(name); z = trace_data()
    return z[f"{k}__units"], z[f"{k}__viol"].astype(np.float32), z[f"{k}__p99"].astype(np.float32), z[f"{k}__backlog_mbit"].astype(np.float32)


def penalty_series(name: str) -> np.ndarray:
    """Weighted late-packet percentage per scenario and second: [E, W]."""
    _, v, _, _ = alloc_arrays(name)
    return (weights()[None, None, :] * 100 * v).sum(-1)


@lru_cache(maxsize=1)
def event_violation() -> "pd.DataFrame":
    """Mean % of late packets of the relevant slice during three kinds of events, per allocator (all 30 test scenarios)."""
    tr = trace_data(); E, W = tr["obs"].shape[0], tr["obs"].shape[2]
    masks = {"IoT report storm\n(IoT slice)": np.zeros((E, W), bool), "VR flash crowd\n(VR slice, busiest 10 %)": np.zeros((E, W), bool), "Surgery session starts\n(surgery slice, 5 s)": np.zeros((E, W), bool)}
    k_storm, k_vr, k_surg = list(masks)
    for e in range(E):
        for k in np.where(tr["storm_frac"][e] > 0)[0]:
            masks[k_storm][e, k:k + 3] = True
        load = tr["obs"][e, 1, :, 0] + tr["obs"][e, 1, :, 1]
        masks[k_vr][e] = load >= np.percentile(load, 90)
        n0 = tr["n"][e, 0]
        for k in range(1, W):
            if n0[k] - n0[k - 1] >= 1:
                masks[k_surg][e, k:k + 5] = True
    sl = {k_storm: 3, k_vr: 1, k_surg: 0}
    rows = []
    for name in ["Equal split", "Best static split", "Strict priority", "Analytic M/G/1 + DP", "Learned latency, last load", "AI allocator", "Oracle"]:
        _, v, _, _ = alloc_arrays(name)
        row = {"allocator": name}
        for ev, m in masks.items():
            row[ev] = 100 * float(v[..., sl[ev]][m].mean()) if m.any() else float("nan")
        rows.append(row)
    return pd.DataFrame(rows).set_index("allocator")
