"""Builds the self-contained 'Delta' canvas (HTML + JS) for one test scenario."""
from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

from . import data, palette

ASSET = Path(__file__).resolve().parent / "assets" / "delta.html"
HERO_ALLOCS = palette.CANVAS_ORDER


def _b(a, dtype):
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode("ascii")


def moments(e: int):
    """Interesting seconds of scenario e, found from the traces."""
    names = HERO_ALLOCS
    idx = {n: i for i, n in enumerate(names)}
    ai, ana, pri = idx["AI allocator"], idx["Analytic M/G/1 + DP"], idx["Strict priority"]
    tr = data.trace_data()
    W = data.scenario_len()
    pen = {n: data.penalty_series(n)[e] for n in names}
    out = []
    storms = np.where(tr["storm_frac"][e] > 0)[0]
    storms = storms[storms >= 40]
    if len(storms):
        out.append(dict(label="IoT storm", step=int(max(storms[len(storms) // 3] - 2, 0)), alloc=ai, cmp=ana))
    vr = tr["obs"][e, 1, :, 0] + tr["obs"][e, 1, :, 1]
    out.append(dict(label="VR flash crowd", step=int(max(np.argmax(np.convolve(vr, np.ones(7) / 7, mode="same")) - 6, 0)), alloc=ai, cmp=pri))
    n0 = tr["n"][e, 0]
    ups = [k for k in range(20, W) if n0[k] - n0[k - 1] >= 1]
    if ups:
        out.append(dict(label="Surgery session starts", step=int(ups[0] - 1), alloc=ai, cmp=ana))
    out.append(dict(label="Priority's worst second", step=int(np.argmax(pen["Strict priority"] - pen["AI allocator"])), alloc=ai, cmp=pri))
    out.append(dict(label="Where AI slips", step=int(np.argmax(pen["AI allocator"] - pen["Analytic M/G/1 + DP"])), alloc=ai, cmp=ana))
    return out


def payload(e: int = 0, start_step: int | None = None, start_alloc: str = "AI allocator", start_cmp: str = "Analytic M/G/1 + DP", paused: bool = False) -> dict:
    tr = data.trace_data()
    W, S = data.scenario_len(), 5
    sl = data.slices()
    allocs = []
    for n in HERO_ALLOCS:
        u, v, p, b = data.alloc_arrays(n)
        short, color, blurb = palette.ALLOCATORS[n]
        allocs.append(dict(
            name=n, short=short, color=color, blurb=blurb,
            units=_b(u[e], np.uint8), viol=_b(np.clip(np.round(v[e] * 250), 0, 250), np.uint8),
            p99=_b(np.clip(np.round(p[e] * 10), 0, 65535), "<u2"), backlog=_b(np.clip(np.round(b[e]), 0, 255), np.uint8)))
    obs = tr["obs"][e]                                              # [S, W, 3]
    load = np.clip(np.round((obs[:, :, 0] + obs[:, :, 1]).T * 10), 0, 65535)   # [W, S] Mbps x 10
    mom = moments(e)
    if start_step is None:
        start_step = next((m["step"] for m in mom if m["label"] == "IoT storm"), 60)
    ai, cmp_ = HERO_ALLOCS.index(start_alloc), HERO_ALLOCS.index(start_cmp)
    return dict(
        S=S, W=W, units=int(tr["units"]), scenarioLabel=f"{e + 1} of {tr['obs'].shape[0]}",
        slices=[dict(name=d["name"], short=d["short"], color=palette.SLICE_COLORS[i], sla=d["sla"], w=float(tr["weights"][i])) for i, d in enumerate(sl)],
        order=palette.LANE_ORDER, allocs=allocs, load=_b(load, "<u2"),
        storm=[int(k) for k in np.where(tr["storm_frac"][e] > 0)[0]],
        moments=mom, startAlloc=ai, startCmp=cmp_, startStep=int(start_step), paused=paused)


def html(**kw) -> str:
    template = ASSET.read_text(encoding="utf-8")
    assert "/*__DATA__*/null" in template
    return template.replace("/*__DATA__*/null", json.dumps(payload(**kw), separators=(",", ":")))


if __name__ == "__main__":
    print(f"delta html: {len(html()) / 1024:.0f} KB")
    print(moments(0))
